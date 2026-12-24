# Mini Arabic GPT

A small Arabic GPT built from scratch in Python and PyTorch: byte-level BPE tokenizer, decoder-only Transformer, data pipeline and training loop. All weights are trained from random initialization.

## Model

| Parameter | Value |
|---|---|
| Parameters | 10,265,472 |
| Vocabulary | 8,192 (byte-level BPE) |
| Context length | 256 |
| Layers / heads | 4 / 4 |
| Model / feed-forward dimension | 320 / 1,280 |

## First training run (baseline)

Data: a 500-document sample of DIA2 (450 train / 25 validation / 25 test), 4,443,190 training tokens.
Hardware: RTX 3060 Ti, BF16, about 981 MB peak allocated memory, 3 epochs (1,629 optimizer steps).

| Epoch | Train loss | Validation loss | Validation perplexity |
|---|---|---|---|
| 1 | 7.998 | 7.439 | 1700.91 |
| 2 | 7.161 | 6.992 | 1087.56 |
| 3 | 6.876 | 6.878 | 970.86 |

The model produces mostly real Arabic words with punctuation, but the text is not yet coherent.

# Mini Arabic GPT

A small Arabic GPT built from scratch in Python and PyTorch: byte-level BPE tokenizer, decoder-only Transformer, data pipeline and training loop. All weights are trained from random initialization.

## Model

| Parameter | Value |
|---|---|
| Parameters | 10,265,472 |
| Vocabulary | 8,192 (byte-level BPE) |
| Context length | 256 |
| Layers / heads | 4 / 4 |
| Model / feed-forward dimension | 320 / 1,280 |

## First training run (baseline)

Data: a 500-document sample of DIA2 (450 train / 25 validation / 25 test), 4,443,190 training tokens.
Hardware: RTX 3060 Ti, BF16, about 981 MB peak allocated memory, 3 epochs (1,629 optimizer steps).

| Epoch | Train loss | Validation loss | Validation perplexity |
|---|---|---|---|
| 1 | 7.998 | 7.439 | 1700.91 |
| 2 | 7.161 | 6.992 | 1087.56 |
| 3 | 6.876 | 6.878 | 970.86 |

The model produces mostly real Arabic words with punctuation, but the text is not yet coherent.

## Usage

Run all commands from the project root. The DIA2 dataset is gated and is not included in this repository. Place the sample at `data/raw/dia2_500_sample.jsonl`.

```bash
pip install -r requirements.txt
python -m pytest tests -q

python data/clean.py
python data/deduplicate.py
python scripts/run_quality_pipeline.py
python data/split.py
python data/encode_dataset.py
python scripts/train.py
python scripts/generate.py --checkpoint checkpoints/run_dia2_500/best.pt --prompt "اللغة العربية"
```

## Next steps

- Compare GPT-2 style weight initialization against this baseline.
- Train for more epochs.
- Build a larger, more diverse corpus and add near-duplicate detection.