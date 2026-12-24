"""Autoregressive Arabic text generation from a Mini Arabic GPT checkpoint."""

import argparse
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel
from tokenizer.bpe import BOS_ID, EOS_ID, ByteLevelBPETokenizer
from training.checkpoint import load_checkpoint_full


def sample_next_token(logits, temperature=0.8, top_k=50, top_p=0.9):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / temperature

    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, top_k).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        # Always keep at least the top token
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        next_sorted = torch.multinomial(probs, num_samples=1)
        return int(sorted_indices.gather(-1, next_sorted).item())

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=120,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    device="cpu",
    add_bos=True,
):
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if add_bos:
        token_ids = [BOS_ID] + prompt_ids
    else:
        token_ids = list(prompt_ids) if prompt_ids else [BOS_ID]

    max_length = model.max_length

    for _ in range(max_new_tokens):
        context = token_ids[-max_length:]
        input_tensor = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(input_tensor)
        next_logits = logits[0, -1, :].float()
        next_id = sample_next_token(
            next_logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        if next_id == EOS_ID:
            break
        token_ids.append(next_id)

    try:
        return tokenizer.decode(token_ids)
    except UnicodeDecodeError:
        # Early/undertrained byte-level BPE models or max_new_tokens truncation
        # can emit incomplete UTF-8 byte sequences. Keep tokenizer.decode strict;
        # only substitute undecodable bytes for display during generation.
        raw = bytearray()
        special_ids = {tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.eos_id}
        for tid in token_ids:
            if tid in special_ids:
                continue
            raw.extend(tokenizer.vocab[tid])
        return bytes(raw).decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description="Generate Arabic text with Mini Arabic GPT.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--prompt", type=str, default="اللغة العربية", help="Arabic prompt text.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-config", type=Path, default=PROJECT_ROOT / "configs" / "model.yaml")
    parser.add_argument("--tokenizer-dir", type=Path, default=PROJECT_ROOT / "tokenizer" / "artifacts")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))["model"]
    tokenizer = ByteLevelBPETokenizer.load(str(args.tokenizer_dir))
    tokenizer.validate()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(**model_config).to(device)
    load_checkpoint_full(args.checkpoint, model, device=device)

    output = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )

    print("\n========== GENERATED TEXT ==========")
    print(output)
    print("====================================")


if __name__ == "__main__":
    main()
