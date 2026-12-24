"""Evaluate a Mini Arabic GPT checkpoint on validation or test token JSON."""

import argparse
import math
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset, load_token_ids
from model.gpt_model import GPTModel
from tokenizer.bpe import ByteLevelBPETokenizer, EOS_ID, PAD_ID
from training.checkpoint import load_checkpoint_full
from training.loss import GPTLoss


@torch.no_grad()
def evaluate_model(model, loader, device, amp_dtype, use_amp, ignore_index=-100):
    model.eval()
    criterion = GPTLoss(ignore_index=ignore_index)
    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        if len(batch) == 3:
            input_ids, targets, doc_ids = batch
        else:
            input_ids, targets = batch
            doc_ids = None

        num_tokens = int((targets != ignore_index).sum().item())
        if num_tokens == 0:
            continue

        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if doc_ids is not None:
            doc_ids = doc_ids.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits = model(input_ids, doc_ids=doc_ids)
            loss = criterion(logits, targets)

        total_loss += float(loss.item()) * num_tokens
        total_tokens += num_tokens

    if total_tokens == 0:
        raise ValueError("Evaluation loader contains no valid (non-ignored) tokens.")

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(min(avg_loss, 50.0))
    return avg_loss, perplexity, total_tokens


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mini Arabic GPT checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "encoded" / "validation.json",
        help="Path to encoded JSON split (validation.json or test.json).",
    )
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs" / "model.yaml")
    parser.add_argument("--tokenizer-dir", type=Path, default=PROJECT_ROOT / "tokenizer" / "artifacts")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args()

    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))["model"]
    tokenizer = ByteLevelBPETokenizer.load(str(args.tokenizer_dir))
    tokenizer.validate()
    if tokenizer.vocab_size != model_config["vocab_size"]:
        raise ValueError(
            f"Vocab mismatch: tokenizer={tokenizer.vocab_size}, model={model_config['vocab_size']}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = False
    amp_dtype = torch.float32
    if device.type == "cuda":
        if args.precision == "bf16" and torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
        elif args.precision == "fp16":
            use_amp = True
            amp_dtype = torch.float16

    tokens = load_token_ids(args.data)
    ctx_len = model_config["max_length"]
    dataset = GPTDataset(
        tokens,
        context_length=ctx_len,
        vocab_size=model_config["vocab_size"],
        stride=ctx_len,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        include_last=True,
        return_doc_ids=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = GPTModel(**model_config).to(device)
    load_checkpoint_full(args.checkpoint, model, device=device)

    avg_loss, ppl, total_tokens = evaluate_model(
        model, loader, device, amp_dtype, use_amp
    )

    print("\n========== EVALUATION REPORT ==========")
    print(f"Checkpoint:   {args.checkpoint}")
    print(f"Split file:   {args.data}")
    print(f"Device:       {device} (precision={args.precision}, amp={use_amp})")
    print(f"Valid tokens: {total_tokens:,} ({len(dataset):,} chunks)")
    print(f"Loss:         {avg_loss:.4f}")
    print(f"Perplexity:   {ppl:.2f}")
    print("=======================================")


if __name__ == "__main__":
    main()
