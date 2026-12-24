"""One-step GPU smoke test and candidate micro-batch memory probe.

Loads the real model, real tokenizer, and ONE small batch from data/encoded/train.json,
executes a single forward + loss + backward + clip + optimizer step (NO training loop,
NO checkpoint saved), and verifies finite loss, finite gradients, and parameter updates.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import GPTDataset, load_token_ids
from model.gpt_model import GPTModel
from tokenizer.bpe import ByteLevelBPETokenizer, EOS_ID, PAD_ID
from training.loss import GPTLoss
from training.optimizer import create_optimizer


def measure_batch_memory(model_config, tokens, batch_size, precision, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ctx_len = model_config["max_length"]
    dataset = GPTDataset(
        tokens[: (batch_size + 1) * ctx_len + 1],
        context_length=ctx_len,
        vocab_size=model_config["vocab_size"],
        stride=ctx_len,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        include_last=True,
        return_doc_ids=True,
    )
    xs, ys, ds = [], [], []
    for i in range(batch_size):
        x, y, d = dataset[i]
        xs.append(x)
        ys.append(y)
        ds.append(d)
    x_batch = torch.stack(xs).to(device)
    y_batch = torch.stack(ys).to(device)
    d_batch = torch.stack(ds).to(device)

    model = GPTModel(**model_config).to(device)
    optimizer = create_optimizer(model, learning_rate=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    criterion = GPTLoss(ignore_index=-100)

    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    use_scaler = device.type == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits = model(x_batch, doc_ids=d_batch)
        loss = criterion(logits, y_batch)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)

    del model, optimizer, scaler, logits, loss, x_batch, y_batch, d_batch
    torch.cuda.empty_cache()

    return peak_alloc_mb, peak_res_mb, elapsed_ms


def main():
    parser = argparse.ArgumentParser(description="One-step GPU smoke test for Mini Arabic GPT.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--probe-batches", action="store_true", help="Also measure peak VRAM for batch sizes 4,8,16,32,64.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = yaml.safe_load((PROJECT_ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))["model"]
    tokenizer = ByteLevelBPETokenizer.load(str(PROJECT_ROOT / "tokenizer" / "artifacts"))
    tokenizer.validate()

    assert tokenizer.vocab_size == model_config["vocab_size"], (
        f"Vocab mismatch: tokenizer={tokenizer.vocab_size}, model={model_config['vocab_size']}"
    )

    train_tokens = load_token_ids(PROJECT_ROOT / "data" / "encoded" / "train.json")
    ctx_len = model_config["max_length"]

    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(f"Total VRAM: {total_b / 1024**3:.2f} GiB | Free VRAM: {free_b / 1024**3:.2f} GiB")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()} | Selected precision: {args.precision}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # Load ONE small batch from real train.json (no full-epoch iteration)
    slice_len = args.batch_size * ctx_len + 1
    dataset = GPTDataset(
        train_tokens[:slice_len],
        context_length=ctx_len,
        vocab_size=model_config["vocab_size"],
        stride=ctx_len,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        include_last=True,
        return_doc_ids=True,
    )
    xs, ys, ds = [], [], []
    for i in range(args.batch_size):
        x, y, d = dataset[i]
        xs.append(x)
        ys.append(y)
        ds.append(d)

    x_batch = torch.stack(xs).to(device)
    y_batch = torch.stack(ys).to(device)
    d_batch = torch.stack(ds).to(device)

    torch.manual_seed(42)
    model = GPTModel(**model_config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = create_optimizer(
        model, learning_rate=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1
    )
    criterion = GPTLoss(ignore_index=-100)

    use_amp = device.type == "cuda" and args.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    use_scaler = device.type == "cuda" and args.precision == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    # Snapshot one parameter before the single update step
    before_param = model.lm_head.weight.detach().clone()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits = model(x_batch, doc_ids=d_batch)
        loss = criterion(logits, y_batch)

    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

    grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    scaler.step(optimizer)
    scaler.update()

    param_updated = not torch.equal(before_param, model.lm_head.weight.detach())
    assert param_updated, "Model parameters were NOT updated!"

    print("\n========== ONE-STEP GPU SMOKE TEST ==========")
    print(f"Model parameters:    {total_params:,}")
    print(f"Tokenizer vocab:     {tokenizer.vocab_size}")
    print(f"Batch shape:         x={tuple(x_batch.shape)}, y={tuple(y_batch.shape)}, doc_ids={tuple(d_batch.shape)}")
    print(f"Valid target tokens: {int((y_batch != -100).sum().item())}")
    print(f"Logits shape:        {tuple(logits.shape)}")
    print(f"Loss (finite=True):  {loss.item():.4f}")
    print(f"Grad norm (pre-clip):{grad_norm:.4f}")
    print(f"Gradients finite:    True")
    print(f"Parameters updated:  {param_updated}")
    if device.type == "cuda":
        print(f"Peak VRAM allocated: {torch.cuda.max_memory_allocated(device) / 1024**2:.2f} MB")
        print(f"Peak VRAM reserved:  {torch.cuda.max_memory_reserved(device) / 1024**2:.2f} MB")
    print("=============================================")

    del model, optimizer, scaler, logits, loss, x_batch, y_batch, d_batch, before_param

    if args.probe_batches and device.type == "cuda":
        print("\n========== CANDIDATE MICRO-BATCH MEMORY PROBE ==========")
        for bs in (4, 8, 16, 32, 64):
            try:
                alloc_mb, res_mb, ms = measure_batch_memory(
                    model_config, train_tokens, bs, args.precision, device
                )
                tok_per_s = (bs * ctx_len) / (ms / 1000.0)
                print(
                    f"  batch_size={bs:>2} ({bs*ctx_len:>6,} tok/microbatch): "
                    f"alloc={alloc_mb:>7.1f} MB | reserved={res_mb:>7.1f} MB | "
                    f"step={ms:>6.1f} ms | ~{tok_per_s:>9,.0f} tok/s"
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  batch_size={bs:>2}: OOM")
                torch.cuda.empty_cache()
        print("========================================================")


if __name__ == "__main__":
    main()
