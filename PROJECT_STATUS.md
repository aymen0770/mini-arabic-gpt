# Mini Arabic GPT — Project Status

**Document:** Project Status and Development Log  
**Last Updated:** December 17, 2026  
**Project:** Mini Arabic GPT  
**Status:** Active Development  
**Current Development Phase:** Arabic Corpus Quality, Deduplication, and Preparation

---

## 1. Project Overview

Mini Arabic GPT is an educational and engineering project focused on building a small Arabic-oriented Generative Pre-trained Transformer (GPT) from scratch using Python and PyTorch.

The project covers the complete pipeline:

1. Text data preparation and quality control.
2. Byte-Level BPE tokenization.
3. Dataset construction.
4. Token and positional embeddings.
5. Transformer architecture.
6. Causal Self-Attention.
7. Training and optimization.
8. Evaluation.
9. Autoregressive text generation.
10. Local inference application.

Development is incremental. Components are implemented and tested independently before integration.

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
| Environment | Local Python virtual environment (`.venv`) |

CUDA tensor operations, model forward/backward operations, and DataLoader GPU transfer have been tested.

## 3. Target Model Configuration

| Parameter | Target value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Vocabulary size | 8,192 |
| Maximum context length | 256 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Model dimension | 320 |
| Head dimension | 80 |
| Feed-forward dimension | 1,280 |
| Activation | GELU |
| Normalization | Pre-LayerNorm |
| Positional encoding | Learned absolute embeddings |
| Dropout | 0.1 |
| Output head | Untied LM head |

The implemented GPT configuration previously produced **10,265,472 parameters**. The target vocabulary size is 8,192; the currently trained tokenizer artifact is still only a small prototype with vocabulary size 369. The model and tokenizer must use matching vocabulary sizes for actual training.

## 4. Completed Model and Training Components

### 4.1 Byte-Level BPE Tokenizer

**Status: Implemented and tested — prototype only**

Implemented in `tokenizer/bpe.py`.

Features:
- UTF-8 byte encoding.
- Initial byte vocabulary and special tokens.
- Pair frequency counting and deterministic merge selection.
- BPE training, encoding, and decoding.
- Saving and loading tokenizer artifacts.

Special token IDs:

| Token | ID |
|---|---:|
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

Byte token IDs: 4–259.

Current experimental tokenizer:
- Initial vocabulary: 260
- Learned merges: 109
- Final vocabulary: 369

Round-trip tests passed for Arabic, English, numbers, punctuation, diacritics, whitespace, emoji, accented Latin characters, and empty strings.

**Limitation:** This tokenizer was trained on a tiny experimental corpus. It is not ready for final training and must be retrained on the selected larger corpus toward vocabulary size 8,192.

### 4.2 Data Preparation and Dataset

**Status: Implemented and tested on small experimental data**

Implemented modules include:
- `data/prepare.py`
- `data/split.py`
- `data/encode_dataset.py`
- `data/dataset.py`

Capabilities:
- Text loading and basic cleaning.
- Empty and invalid document handling.
- Exact duplicate document removal using SHA-256 in the original preparation pipeline.
- Reproducible train/validation/test splitting.
- Dataset tokenization and encoding.
- Fixed-length input sequences and next-token targets.
- Sliding-window indexing and PyTorch DataLoader support.

The original tiny prototype corpus contained 6 documents; 5 remained after cleaning and duplicate removal. Its split was 3 train, 1 validation, and 1 test. These figures describe the prototype corpus, not the newer DIA2 sample.

Dataset tests verified next-token alignment (`x[1:] == y[:-1]`), tensor shapes, batching, and GPU transfer.

### 4.3 Embeddings

**Status: Implemented and tested**

Implemented in `model/embeddings.py`:
- `TokenEmbedding`
- `PositionalEmbedding`
- `InputEmbedding`

Configuration:
- Vocabulary size: 8,192
- Embedding dimension: 320
- Maximum sequence length: 256

Tests covered output shapes, dtype, backpropagation, and gradients.

### 4.4 Layer Normalization

**Status: Implemented and tested**

Implemented in `model/layer_norm.py` as a custom `LayerNorm`.

Tests covered:
- Output shape preservation.
- Mean and variance behavior.
- Scale and shift parameters.
- Gradient propagation.

### 4.5 Attention and Transformer Architecture

**Status: Implemented and tested**

Implemented modules:
- `model/attention.py`
- `model/feed_forward.py`
- `model/transformer_block.py`
- `model/gpt_model.py`

Implemented functionality:
- Causal multi-head self-attention.
- Four attention heads with head dimension 80.
- Feed-forward network: 320 → 1,280 → 320.
- GELU activation.
- Pre-LayerNorm Transformer blocks.
- Residual connections.
- Final normalization and language-model output head.

The assembled GPT model was tested with forward and backward passes on CPU and GPU. The configured model produced logits with shape `[batch, sequence, 8192]` and a parameter count of 10,265,472.

Known implementation notes from earlier testing:
- The attention mask is recreated during each forward pass.
- Attention dropout and a padding mask were not included in the tested implementation.
- Explicit input-shape and maximum-position validation can be strengthened.
- These points should be reviewed before large-scale training.

### 4.6 Optimizer, Scheduler, and Loss

**Status: Implemented and tested**

Implemented:
- `training/optimizer.py`
- `training/scheduler.py`
- `training/loss.py`

Configuration and behavior:
- AdamW optimizer.
- Separate weight-decay and no-decay parameter groups.
- Learning-rate warmup followed by cosine decay.
- Cross-entropy language-model loss.
- Gradient clipping is part of the target training configuration, but the full training loop is not yet implemented.

Parameter grouping was checked:
- Decay group: 10,240,000 parameters.
- No-decay group: 25,472 parameters.
- Total: 10,265,472 parameters.

**Important:** An end-to-end Trainer/Training Loop, checkpoint workflow, and actual model training have not yet been completed.

## 5. Arabic Dataset Acquisition and Quality Work

### 5.1 DIA2 Dataset

Dataset:
`DIA2-Arabic/DIA2-Dataset-Non-Diacritized`

The dataset is gated. Access was approved and authentication was completed using the Hugging Face CLI. The full dataset was not downloaded because of its very large size; selected streaming samples were used instead.

Observed schema:
- `text`
- `URL`
- `source`
- `unique_id`
- `text_type`

Sources encountered include:
- ArWiki
- mC4
- OSCAR
- arabicnews

### 5.2 Exploratory Samples

Samples collected and inspected:
- 1,000-document streaming sample, initially drawn from ArWiki records.
- 50-document diverse sample taken from several shards.
- 500-document sample used for a more substantial quality audit.

The 50-document sample was exploratory, not statistically representative. It contained a mixture of ArWiki, mC4, OSCAR, and arabicnews records.

Source observations:
- ArWiki: generally encyclopedic.
- arabicnews: generally journalistic and often shorter.
- OSCAR: retained for further evaluation.
- mC4: variable quality, with some commercial, SEO, or noisy pages; selective filtering is appropriate.

These observations are provisional and should be revisited using larger, stratified samples.

### 5.3 Cleaning and Quality Assessment

Implemented:
- `data/clean.py`
- `data/quality.py`
- `data/filtering.py`
- `scripts/run_quality_pipeline.py`
- `scripts/analyze_quality_report.py`
- `scripts/inspect_500_review.py`
- `scripts/audit_500_content.py`

The cleaning stage normalizes text formatting while preserving the raw source data. The quality stage calculates document metrics such as character count, word count, Arabic-character ratio, URL count, and repeated-word ratio.

Current filtering behavior:
- Empty or zero-word documents: reject.
- 1–29 words: reject.
- 30–99 words: review.
- Arabic ratio below 0.30: review.
- More than 10 URLs: review.
- Repeated-word ratio is diagnostic only; it is not used as an automatic rejection rule.

### 5.4 500-Document Quality Audit

Latest recorded results for the 500-document sample:

| Decision | Documents | Percentage |
|---|---:|---:|
| Accepted | 471 | 94.2% |
| Review | 29 | 5.8% |
| Rejected | 0 | 0% |

All 29 review records were classified for being short (30–99 words). Manual inspection found that many were coherent and potentially useful short news or article texts. They should not be rejected automatically based on length alone.

The sample contained 0 URLs after cleaning in the recorded audit.

## 6. Exact Duplicate-Line Experiment

**Status: Implemented, tested, committed, and pushed on an experiment branch**

Implemented:
- `data/deduplicate.py`
- `scripts/test_deduplicate.py`
- `scripts/test_deduplicated_dataset.py`

The experiment removes exact duplicate non-empty lines within each document while preserving line order and blank lines. It writes a separate output file and does not overwrite the cleaned input.

Recorded results:
- Documents processed: 500
- Duplicate lines removed: 106
- Characters before: 19,033,267
- Characters after: 19,019,602
- Characters removed: 13,665

The integrity checks confirmed:
- The original and output datasets each contain 500 documents.
- Document IDs remain unique and preserved.
- The `dedup_removed_lines` field is non-negative.
- The original cleaned dataset remains unchanged.

The five unit tests for the deduplication function passed, and the dataset integrity checks passed.

**Interpretation:** The removed text represents a small fraction of the sample. Exact repeated-line removal is a conservative cleanup step; it does not detect paraphrases or near-duplicate documents. Repeated lines should not be removed across documents without a separate policy, since boilerplate and legitimate shared text can occur.

## 7. Git and GitHub Status

Repository:
`https://github.com/aymen0770/mini-arabic-gpt`

Relevant branches:
- `main`: main development line.
- `experiment/data-deduplication`: isolated duplicate-line experiment.

Latest recorded experiment commit:

`4ffe4a1 Add exact duplicate line removal pipeline`

The experiment branch was successfully pushed to GitHub and tracks:

`origin/experiment/data-deduplication`

Latest reported Git status:
- Current branch: `experiment/data-deduplication`
- Branch up to date with origin.
- Working tree clean.

The experiment has **not** been merged into `main`. Keep it isolated until the results and implementation are reviewed.

An earlier commit on `main` recorded the DIA2 sample analysis and quality audit:
`1231359 Add DIA2 sample analysis and quality audit`

## 8. Current Development Position

The project has progressed beyond the earlier December 16 status document: Causal Self-Attention, Feed-Forward Network, Transformer Block, the assembled GPT model, optimizer, scheduler, and loss have since been implemented and tested.

The current focus is no longer the first implementation of Self-Attention. It is improving and validating the Arabic corpus before using it for final tokenizer training and model training.

The most recent completed milestone is exact duplicate-line removal on an isolated experiment branch.

**Near-duplicate document detection has not yet been implemented.** A Jaccard-similarity test file was proposed in the conversation, but there is no confirmation that it has been created or committed.

## 9. Remaining Roadmap

### Phase A — Corpus Quality and Deduplication

- [x] Obtain access to DIA2 and inspect its schema.
- [x] Create exploratory samples.
- [x] Implement formatting cleanup.
- [x] Implement document-quality metrics.
- [x] Implement initial filtering rules.
- [x] Audit a 500-document sample.
- [x] Implement exact duplicate-line removal as an experiment.
- [ ] Review the experiment and decide whether to merge it into `main`.
- [ ] Implement near-duplicate detection between documents.
- [ ] Evaluate similarity thresholds on manually inspected Arabic examples.
- [ ] Expand stratified sampling across sources and shards.
- [ ] Define source-specific quality policies.
- [ ] Build and validate a larger production corpus.
- [ ] Review dataset licensing and usage conditions.

### Phase B — Tokenizer and Dataset Finalization

- [ ] Finalize the production corpus.
- [ ] Retrain Byte-Level BPE on the selected corpus.
- [ ] Validate the target vocabulary size of 8,192.
- [ ] Ensure model vocabulary size matches tokenizer vocabulary size.
- [ ] Decide and test BOS/EOS insertion policy.
- [ ] Regenerate train, validation, and test token files.
- [ ] Validate dataset integrity and sequence construction at scale.

### Phase C — Training Pipeline

- [x] Implement optimizer.
- [x] Implement learning-rate scheduler.
- [x] Implement language-model loss.
- [ ] Implement end-to-end Trainer and training loop.
- [ ] Add gradient clipping to the loop.
- [ ] Add mixed-precision training after verifying GPU support and numerical stability.
- [ ] Add checkpoint saving and resuming.
- [ ] Add training and validation logging.
- [ ] Run a small overfit test on a tiny batch before full training.

### Phase D — Evaluation and Generation

- [ ] Validation loss.
- [ ] Perplexity.
- [ ] Test-set evaluation.
- [ ] Autoregressive generation.
- [ ] Temperature sampling.
- [ ] Top-k sampling.
- [ ] Top-p sampling.
- [ ] Qualitative Arabic generation review.

### Phase E — Local Application

- [ ] Local inference interface.
- [ ] Model loading and configuration.
- [ ] Text generation interface.
- [ ] Documentation and usage instructions.

## 10. Known Limitations and Risks

1. The current corpus is still a collection of samples, not a finalized production dataset.
2. The tokenizer vocabulary is 369, not the target 8,192.
3. The final tokenizer must be trained on the finalized corpus.
4. The model and tokenizer vocabulary sizes must match.
5. The complete training loop has not been implemented.
6. No actual model training has been performed.
7. No validation perplexity or generation-quality evaluation exists yet.
8. Near-duplicate detection across documents is not implemented.
9. mC4 and other sources require broader quality assessment.
10. Short documents should be reviewed contextually rather than rejected automatically.
11. Attention implementation details such as padding behavior, attention dropout, and input validation should be reviewed before large-scale training.
12. The dataset pipeline has not yet been validated on the full intended corpus scale.

## 11. Development Principles

- Implement one component at a time.
- Understand the mathematics before implementation.
- Test every component independently.
- Verify tensor dimensions explicitly.
- Verify gradient propagation.
- Test CPU and GPU compatibility.
- Keep raw data unchanged.
- Keep experimental changes isolated in Git branches.
- Do not treat exploratory samples as production-ready data.
- Do not mark a component complete before its tests pass.
- Keep model and tokenizer configurations consistent.

## 12. Immediate Next Action

Continue the data-quality experiment by implementing **near-duplicate detection between documents**.

Suggested first step:
- Implement a simple word-set Jaccard similarity function.
- Test identical, disjoint, similar, empty, and word-order-independent examples.
- Inspect real Arabic document pairs before choosing any automatic removal threshold.

MinHash or another approximate method can be considered later if pairwise comparison becomes too expensive for the corpus size.

---

## Project Status Summary

The project now has a tested prototype Byte-Level BPE tokenizer, data preparation and dataset modules, embeddings, Layer Normalization, Causal Self-Attention, Feed-Forward Network, Transformer Blocks, an assembled GPT model, and optimizer/scheduler/loss components.

The DIA2 data-acquisition and quality-audit workflow has produced a 500-document sample with 471 accepted records and 29 review records. An exact duplicate-line removal experiment processed the sample, passed its integrity tests, and was committed and pushed on `experiment/data-deduplication`.

The immediate focus is near-duplicate detection and building a larger, higher-quality Arabic corpus. The tokenizer still needs to be retrained on the finalized corpus, and the end-to-end training loop and actual model training remain outstanding.

**No model training has been performed yet.**
