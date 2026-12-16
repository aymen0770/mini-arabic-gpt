# Mini Arabic GPT — Project Status

**Document:** Project Status and Development Log  
**Last Updated:** December 16, 2026  
**Project:** Mini Arabic GPT  
**Status:** Active Development  
**Current Development Phase:** Self-Attention Implementation Preparation

---

## 1. Project Overview

Mini Arabic GPT is an educational and engineering project focused on building a small Arabic-oriented Generative Pre-trained Transformer (GPT) from scratch using Python and PyTorch.

The project aims to implement and understand the complete pipeline:

1. Text data preparation.
2. Byte-Level BPE Tokenization.
3. Dataset construction.
4. Token and positional embeddings.
5. Transformer architecture.
6. Causal Self-Attention.
7. Training and optimization.
8. Evaluation.
9. Text generation.
10. Local application and inference.

The implementation is developed incrementally, with separate tests for each major component.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Operating System | Windows |
| IDE | Visual Studio Code |
| Python | 3.11.9 |
| Deep Learning Framework | PyTorch |
| PyTorch Version | 2.15.0+cu134 |
| CUDA Availability | True |
| GPU | NVIDIA GeForce RTX 3060 Ti |
| GPU VRAM | 8 GB |
| System RAM | 16 GB |
| Environment | Local Python virtual environment (.venv) |

The GPU has been tested successfully using CUDA tensor operations and matrix multiplication.

## 3. Project Directory Structure

Current project organization:

```text
mini-arabic-gpt/
│
├── configs/
│   ├── tokenizer.yaml
│   └── data.yaml
│
├── data/
│   ├── raw/
│   │   ├── tokenizer_corpus.txt
│   │   └── corpus.txt
│   ├── processed/
│   ├── splits/
│   ├── metadata/
│   ├── prepare.py
│   ├── split.py
│   ├── encode_dataset.py
│   └── dataset.py
│
├── tokenizer/
│   ├── __init__.py
│   ├── bpe.py
│   └── artifacts/
│       ├── vocab.json
│       ├── merges.txt
│       └── config.json
│
├── model/
│   ├── __init__.py
│   ├── embeddings.py
│   └── layer_norm.py
│
├── training/
│   └── __init__.py
│
├── evaluation/
│   └── __init__.py
│
├── generation/
│   └── __init__.py
│
├── app/
├── scripts/
├── tests/
├── checkpoints/
├── logs/
├── docs/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Note: The directory tree represents the documented project structure. Some folders are still empty or awaiting implementation.

## 4. Hardware and Model Configuration

Target model configuration:

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Vocabulary size | 8,192 |
| Maximum context length | 256 |
| Number of Transformer layers | 4 |
| Number of attention heads | 4 |
| Model dimension | 320 |
| Head dimension | 80 |
| Feed-forward dimension | 1,280 |
| Activation | GELU |
| Normalization | Pre-LayerNorm |
| Positional encoding | Learned absolute embeddings |
| Dropout | 0.1 |
| Output head | Untied LM head |

Estimated total model parameters: approximately 10.25 million.

The final parameter count must be verified after implementing the complete model.

## 5. Completed Development Work

### 5.1 Project Initialization

**Status: Completed**

- Created the project directory structure.
- Created the Python virtual environment.
- Installed the required dependencies.
- Configured `.gitignore`.
- Verified Python and PyTorch availability.

### 5.2 GPU and CUDA Verification

**Status: Completed**

Verified:

- CUDA availability.
- GPU identification.
- Tensor allocation on CUDA.
- Matrix multiplication on the GPU.
- DataLoader batch transfer to GPU.

Detected GPU:

`NVIDIA GeForce RTX 3060 Ti`

### 5.3 Project Documentation

**Status: In Progress**

Documents prepared:

- `01_PROJECT_PLAN_30_DAYS.md`
- `02_SYSTEM_ARCHITECTURE.md`
- `03_SYSTEM_DESIGN_AND_PIPELINES.md`
- `04_ADR_AND_TRADEOFFS.md`
- `05_BPE_MATHEMATICAL_FOUNDATIONS.tex`
- `06_embeddings_mathematical_foundations.tex`
- `07_self_attention_mathematical_foundations_en.tex`

Important: Some earlier documents were drafted in the development conversation and must be verified as actual files in the `docs/` directory.

The English Self-Attention mathematical document was generated on December 16, 2026.

### 5.4 Byte-Level BPE Tokenizer

**Status: Implemented and Tested — Prototype**

Implemented in:

`tokenizer/bpe.py`

Features:

- UTF-8 byte encoding.
- Initial byte vocabulary.
- Special tokens.
- Pair frequency counting.
- Deterministic best-pair selection.
- Left-to-right pair merging.
- BPE training.
- Tokenizer serialization and loading.
- Encoding and decoding.
- ByteLevelBPETokenizer class.

Special token IDs:

| Token | ID |
|---|---:|
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

Byte token IDs: 4–259.

Experimental tokenizer results:

| Metric | Result |
|---|---:|
| Initial vocabulary | 260 |
| Learned merges | 109 |
| Final vocabulary | 369 |

The tokenizer passed round-trip tests for Arabic, English, numbers, punctuation, diacritics, whitespace, newlines, emoji, accented Latin characters, and empty strings.

**Important limitation:** The current corpus is experimental and too small for production training. The vocabulary has not yet reached the target size of 8,192.

### 5.5 Data Preparation Pipeline

**Status: Implemented and Tested — Experimental Dataset**

Implemented:

- Text loading.
- Basic text cleaning.
- Empty document filtering.
- Minimum and maximum document length checks.
- Duplicate document removal using SHA-256.
- Train/validation/test splitting.
- Reproducible random splitting.

Experimental corpus results:

| Metric | Result |
|---|---:|
| Original documents | 6 |
| Clean documents | 5 |
| Training documents | 3 |
| Validation documents | 1 |
| Test documents | 1 |

Data split configuration:

- Training: 90%
- Validation: 5%
- Test: 5%
- Random seed: 42

For very small corpora, the implementation uses a special split rule to ensure all three splits are non-empty.

### 5.6 Dataset Tokenization and Encoding

**Status: Implemented and Tested**

Implemented in:

`data/encode_dataset.py`

Encoded dataset statistics:

| Split | Characters | Tokens |
|---|---:|---:|
| Train | 356 | 249 |
| Validation | 135 | 132 |
| Test | 124 | 81 |

Tests verified:

- Valid JSON output.
- Token IDs within the tokenizer vocabulary.
- Successful decoding.
- All three dataset splits.

### 5.7 PyTorch Dataset and DataLoader

**Status: Implemented and Tested**

Implemented in:

`data/dataset.py`

The `GPTDataset` class provides:

- Fixed-length input sequences.
- Next-token targets.
- Sliding-window indexing.
- PyTorch tensor conversion.

Tested:

- Context length: 32.
- Batch size: 4.
- Input and target shapes.
- Next-token alignment.
- DataLoader batching.
- GPU tensor transfer.

The next-token relationship was verified:

`x[1:] == y[:-1]`

GPU DataLoader tests passed successfully.

### 5.8 Token Embeddings

**Status: Implemented and Tested**

Implemented in:

`model/embeddings.py`

Class:

`TokenEmbedding`

Configuration:

- Vocabulary size: 8,192.
- Embedding dimension: 320.

Parameter count:

`8,192 × 320 = 2,621,440`

Tested:

- Input shape.
- Output shape.
- Float32 output.
- Backpropagation.
- Gradient availability.

All tests passed.

### 5.9 Positional Embeddings

**Status: Implemented and Tested**

Implemented in:

`model/embeddings.py`

Class:

`PositionalEmbedding`

Configuration:

- Maximum sequence length: 256.
- Embedding dimension: 320.

Parameter count:

`256 × 320 = 81,920`

Tested:

- Output shape.
- Output dtype.
- Backpropagation.
- Gradient availability.

All tests passed.

### 5.10 Combined Input Embeddings

**Status: Implemented and Tested**

Implemented in:

`model/embeddings.py`

Class:

`InputEmbedding`

Combines:

- TokenEmbedding.
- PositionalEmbedding.
- Dropout.

The output is the sum of token and position representations, followed by dropout.

Tested:

- Input shape: `[4, 32]`
- Output shape: `[4, 32, 320]`
- Token embedding gradients.
- Positional embedding gradients.

All tests passed.

Combined embedding parameters:

`2,703,360`

### 5.11 Layer Normalization

**Status: Implemented and Tested**

Implemented in:

`model/layer_norm.py`

Class:

`LayerNorm`

Features:

- Learnable scale parameter.
- Learnable shift parameter.
- Numerical stability epsilon.
- Normalization over the final feature dimension.

Configuration:

- Embedding dimension: 320.
- Epsilon: 1e-5.

Parameter count:

`320 + 320 = 640`

Tests verified:

- Output shape preservation.
- Mean approximately zero.
- Variance approximately one.
- Scale gradients.
- Shift gradients.

All tests passed.

### 5.12 Self-Attention Mathematical Foundations

**Status: Mathematical Preparation Completed — Code Not Yet Implemented**

Prepared the English LaTeX document:

`07_self_attention_mathematical_foundations_en.tex`

Covered topics:

- Query, Key, and Value projections.
- Attention score computation.
- Scaled Dot-Product Attention.
- Causal masking.
- Softmax.
- Value aggregation.
- Multi-Head Attention.
- Head concatenation.
- Output projection.
- Tensor shape analysis.
- PyTorch implementation notes.

Target attention configuration:

- Model dimension: 320.
- Attention heads: 4.
- Head dimension: 80.
- Maximum context length: 256.

**Important:** Causal Self-Attention has not yet been implemented in Python. The project is currently at the transition from mathematical preparation to implementation.

## 6. Current Model Parameter Accounting

Known implemented parameters:

| Component | Parameters |
|---|---:|
| Token Embedding | 2,621,440 |
| Positional Embedding | 81,920 |
| Layer Normalization | 640 |
| **Known total** | **2,703,?** |

The exact known total is:

`2,621,440 + 81,920 + 640 = 2,703,?`

This total must be recalculated and verified in code before using it in final reports.

Note: The current model components are separate modules. A complete GPT model has not yet been assembled.

## 7. Current Development Position

The next implementation task is:

**Causal Self-Attention in PyTorch.**

Planned implementation sequence:

1. Implement Query, Key, and Value projections.
2. Verify projection tensor shapes.
3. Split the projections into four attention heads.
4. Implement the causal mask.
5. Compute scaled attention scores.
6. Apply Softmax.
7. Aggregate Value vectors.
8. Concatenate the attention heads.
9. Implement the final output projection.
10. Test shapes, causal behavior, and gradients.

After attention, development will continue with:

- Feed-Forward Network.
- Transformer Block.
- Residual connections.
- Pre-LayerNorm integration.
- Full GPT model.
- Parameter count verification.

## 8. Remaining Development Roadmap

### Phase A — Transformer Components

- [ ] Causal Self-Attention.
- [ ] Multi-Head Attention tests.
- [ ] Feed-Forward Network.
- [ ] Transformer Block.
- [ ] Residual connections.
- [ ] Pre-LayerNorm integration.

### Phase B — Full GPT Architecture

- [ ] GPT model assembly.
- [ ] Language modeling head.
- [ ] Forward pass.
- [ ] Causal behavior verification.
- [ ] Parameter count verification.
- [ ] CPU and GPU compatibility tests.

### Phase C — Training Pipeline

- [ ] Training configuration.
- [ ] Cross-entropy loss.
- [ ] AdamW optimizer.
- [ ] Learning-rate warmup.
- [ ] Cosine decay scheduler.
- [ ] Gradient clipping.
- [ ] Mixed precision.
- [ ] Checkpoint saving and loading.
- [ ] Training and validation loops.

### Phase D — Dataset Expansion

- [ ] Collect a larger Arabic text corpus.
- [ ] Review licensing and data quality.
- [ ] Remove duplicates and corrupted samples.
- [ ] Build production-quality dataset splits.
- [ ] Retrain BPE tokenizer toward vocabulary size 8,192.
- [ ] Regenerate encoded datasets.

### Phase E — Evaluation and Generation

- [ ] Validation loss.
- [ ] Perplexity.
- [ ] Test-set evaluation.
- [ ] Autoregressive generation.
- [ ] Temperature sampling.
- [ ] Top-k sampling.
- [ ] Top-p sampling.
- [ ] Generation quality analysis.

### Phase F — Local Application

- [ ] Local inference interface.
- [ ] Text generation interface.
- [ ] Model loading.
- [ ] Configuration management.
- [ ] Documentation and usage instructions.

## 9. Known Limitations and Technical Notes

1. The current corpus is only a small experimental dataset.
2. The current tokenizer vocabulary contains 369 tokens, not the target 8,192.
3. Tokenizer training and production corpus preparation need further validation.
4. BOS and EOS token insertion is not yet automatically integrated into the encoding pipeline.
5. The dataset pipeline is tested, but has not been validated on a large corpus.
6. The full Transformer architecture does not yet exist.
7. No model training has been performed.
8. No language-generation quality evaluation has been performed.
9. Device and dtype handling should be reviewed when integrating all modules.
10. Earlier LaTeX documents should be checked before being treated as final references.

## 10. Development Principles

The project follows these principles:

- Implement one component at a time.
- Understand the mathematics before implementation.
- Test every component independently.
- Verify tensor dimensions explicitly.
- Test gradient propagation.
- Verify GPU compatibility.
- Keep code modular.
- Document architectural decisions.
- Do not treat experimental data as production-ready.
- Do not mark a component complete before its tests pass.

## 11. Immediate Next Action

Implement and test the Query, Key, and Value projections for Causal Self-Attention.

The next source file will be:

`model/attention.py`

The implementation will proceed incrementally, with a dedicated test script for each important behavior.

---

**Project Status Summary**

The data pipeline, experimental Byte-Level BPE tokenizer, PyTorch dataset, embeddings, and Layer Normalization have been implemented and tested.

The mathematical foundation of Self-Attention has been documented.

The next milestone is the first implementation of Causal Self-Attention in PyTorch.

**No complete GPT model has been trained yet.**