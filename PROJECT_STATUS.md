# Mini Arabic GPT — Project Status

**Document:** Project Status and Development Log  
**Last Updated:** December 24, 2026  
**Project:** Mini Arabic GPT  
**Status:** Active Development  
**Current Development Phase:** Training Pipeline Finalization and Production-Run Readiness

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

The implemented GPT configuration currently produces **10,265,472 parameters**. The model and 8,192-entry tokenizer artifact use matching vocabulary sizes.

## 4. Completed Model and Training Components

### 4.1 Byte-Level BPE Tokenizer

**Status: Implemented and tested — production-size prototype artifact available**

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

The original tiny experimental tokenizer used 369 vocabulary entries.

The current artifact in `tokenizer/artifacts/` has been retrained on the 450-document DIA2 training split:
- Target vocabulary: 8,192
- Initial vocabulary: 260
- Learned merges: 7,932
- Final vocabulary: 8,192

Round-trip tests passed for Arabic, English, numbers, punctuation, diacritics, whitespace, emoji, accented Latin characters, and empty strings.

An independent equivalence test confirms that the optimized encoder matches the original sequential reference implementation on diverse and randomized strings, and across the real DIA2 validation split.

**Remaining limitation:** the tokenizer was trained on the 500-document DIA2 sample, not on the full production corpus. It must be retrained again if the finalized corpus differs.

### 4.2 Data Preparation and Dataset

**Status: Implemented and tested; now includes a 500-document encoded DIA2 pipeline**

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

The DIA2 500-document splits have been prepared and encoded with BOS/EOS boundaries:

| Split | Documents | Encoded tokens |
|---|---:|---:|
| Train | 450 | 4,443,190 |
| Validation | 25 | 165,141 |
| Test | 25 | 463,761 |

The train split contains 4.44 million token IDs, and the encoded artifacts report tokenizer vocabulary size 8,192.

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
- Gradient clipping is implemented in the training loop.

Parameter grouping was checked:
- Decay group: 10,240,000 parameters.
- No-decay group: 25,472 parameters.
- Total: 10,265,472 parameters.

**Status: Implemented and tested on the `feature/training-loop` branch**

The training loop now includes:
- Token-weighted gradient accumulation.
- BF16/FP16/FP32 precision selection.
- Gradient clipping.
- AdamW and cosine scheduler integration.
- Mid-epoch and completed-epoch resume support.
- Atomic latest, epoch, and best checkpoint saving.
- Python, NumPy, CPU, and CUDA RNG-state restoration.
- Checkpoint configuration compatibility validation.
- Packed-document batching with cross-document attention masking and target masking.
- Validation isolation and perplexity reporting.
- Test-set evaluation and checkpoint generation scripts.

Autoregressive generation supports temperature, top-k, and top-p sampling, plus greedy decoding.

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
- `main`: stable development line through the DIA2 quality-audit commit.
- `experiment/data-deduplication`: isolated exact-deduplication experiment.
- `feature/training-loop`: active branch containing the latest training, tokenizer, encoding, evaluation, and generation work.

Latest relevant commits on `feature/training-loop`:
- `5e56d4f Complete Arabic GPT training readiness and tokenizer pipeline`
- `02011f3 Optimize tha BPE memory with intrusive linked lists`
- `88ff5d2 Optimize BPE tokenizer and improve training pipeline`

The latest feature branch tracks `origin/feature/training-loop`.

The exact-deduplication experiment branch has not been merged into `main`. The active implementation of document and line deduplication has also been brought into `feature/training-loop` and is covered by unit tests.

The project currently has unrelated unstaged documentation changes in the four numbered architecture/plan documents. Those files are not being used to replace or modify this status report.

## 8. Current Development Position

The project has moved from component implementation into integrated pipeline readiness.

Recent completed work:
- Causal self-attention, Transformer blocks, GPT assembly, optimizer, scheduler, and loss were implemented and tested.
- The exact duplicate-line/document-deduplication implementation was added and tested.
- A 500-document DIA2 sample was cleaned, split, and encoded.
- The tokenizer was trained to exactly 8,192 entries and validated against the sequential reference implementation.
- The model and tokenizer configurations now both use vocabulary size 8,192.
- The end-to-end trainer, resume/checkpoint workflow, evaluation script, and generation script are implemented.
- Document-boundary masking, relative document positions, packed-dataset handling, and cross-document leakage tests are implemented.

The most recent targeted test suites pass in the local environment: 59 tests passed across training readiness, tokenizer encode equivalence, and the full pipeline.

**Near-duplicate document detection has not yet been implemented.** No Jaccard, MinHash, or similarity-threshold implementation is present in the current codebase.

## 9. Remaining Roadmap

### Phase A — Corpus Quality and Deduplication

- [x] Obtain access to DIA2 and inspect its schema.
- [x] Create exploratory samples.
- [x] Implement formatting cleanup.
- [x] Implement document-quality metrics.
- [x] Implement initial filtering rules.
- [x] Audit a 500-document sample.
- [x] Implement exact duplicate-line removal as an experiment.
- [x] Implement exact document-level SHA-256 deduplication.
- [ ] Review the experiment and decide whether to merge it into `main`.
- [ ] Implement near-duplicate detection between documents.
- [ ] Evaluate similarity thresholds on manually inspected Arabic examples.
- [ ] Expand stratified sampling across sources and shards.
- [ ] Define source-specific quality policies.
- [ ] Build and validate a larger production corpus.
- [ ] Review dataset licensing and usage conditions.

### Phase B — Tokenizer and Dataset Finalization

- [ ] Finalize the production corpus.
- [x] Retrain Byte-Level BPE on the selected DIA2 sample.
- [x] Validate the target vocabulary size of 8,192.
- [x] Ensure model vocabulary size matches tokenizer vocabulary size.
- [ ] Decide and test BOS/EOS insertion policy.
- [x] Generate train, validation, and test token files for the 500-document sample.
- [ ] Validate dataset integrity and sequence construction at full production corpus scale.

### Phase C — Training Pipeline

- [x] Implement optimizer.
- [x] Implement learning-rate scheduler.
- [x] Implement language-model loss.
- [x] Implement end-to-end Trainer and training loop.
- [x] Add gradient clipping to the loop.
- [x] Add mixed-precision training (BF16, FP16, and FP32 selection).
- [x] Add checkpoint saving and resuming.
- [x] Add training and validation logging.
- [x] Add a tiny-batch/overfit-style training test.
- [ ] Run and document an actual DIA2 training experiment.

### Phase D — Evaluation and Generation

- [x] Implement validation-loss and perplexity evaluation.
- [x] Implement test-set evaluation.
- [x] Implement autoregressive generation.
- [x] Implement temperature sampling.
- [x] Implement top-k sampling.
- [x] Implement top-p sampling.
- [ ] Qualitative Arabic generation review.
- [ ] Run evaluation on a trained production checkpoint.

### Phase E — Local Application

- [ ] Local inference interface.
- [ ] Model loading and configuration.
- [ ] Text generation interface.
- [ ] Documentation and usage instructions.

## 10. Known Limitations and Risks

1. The current corpus is still a collection of samples, not a finalized production dataset.
2. The current tokenizer is trained on the 500-document DIA2 sample, not the intended final corpus.
3. The final tokenizer may need to be retrained on the finalized corpus.
4. No actual DIA2 or full-corpus model training run has been documented.
5. No trained checkpoint with meaningful validation perplexity or qualitative results exists yet.
6. Near-duplicate detection across documents is not implemented.
7. The 500-document split is not a production-scale corpus.
8. mC4 and other sources require broader quality assessment.
9. Short documents should be reviewed contextually rather than rejected automatically.
10. Attention implementation details such as padding behavior, attention dropout, and input validation should be reviewed before large-scale training.
11. The dataset pipeline has not yet been validated on the full intended corpus scale.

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

## 12. Immediate Next Actions

1. Merge or formally review the active `feature/training-loop` work and the exact-deduplication changes.
2. Implement **near-duplicate document detection** with explicit test coverage.
3. Inspect real Arabic duplicate and near-duplicate pairs before selecting thresholds.
4. Expand the corpus and stratify documents by source/shard.
5. Retrain the tokenizer and regenerate the encoded splits for the finalized corpus.
6. Start a small production-config training run and record loss, perplexity, checkpoint, and generation results.

MinHash or another approximate method can be considered if pairwise comparison becomes too expensive for the corpus size.

---

## Project Status Summary

The project now has a complete implementation surface from corpus cleaning and encoding through an 8,192-vocabulary Byte-Level BPE tokenizer, document-aware GPT datasets, model components, training/checkpoint infrastructure, evaluation, and generation.

The DIA2 data-acquisition and quality-audit workflow produced a 500-document sample with 471 accepted records and 29 review records. Exact document and duplicate-line cleanup are implemented and tested. The 500-document train/validation/test splits contain 450/25/25 documents and 4.44 million training token IDs.

The `feature/training-loop` branch contains the latest integrated work and passes 59 targeted pipeline, readiness, and tokenizer-equivalence tests. The next major steps are near-duplicate detection, production-corpus expansion, final tokenizer regeneration, and a documented real training/evaluation run.

**No full-corpus or meaningful DIA2 model training run has been completed; existing epoch checkpoints are test/smoke artifacts, not evidence of a production training run.**
