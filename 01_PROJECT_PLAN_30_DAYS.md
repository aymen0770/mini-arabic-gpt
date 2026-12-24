

# My Mini Arabic GPT — 30-Day Development Plan
# خطة تطوير Mini Arabic GPT خلال 30 يوماً

## Project Overview | نظرة عامة على المشروع

This document defines a 30-day development roadmap for building a small Arabic language model from scratch. It specifies the project scope, technical targets, daily milestones, expected deliverables, completion criteria, and risk-mitigation procedures.

The project uses PyTorch and a decoder-only Transformer architecture. All model weights are initialized randomly and trained from scratch, without relying on pretrained language models or external inference APIs.

The objective is to develop an independently implemented Arabic language model whose tokenizer, data pipeline, architecture, training process, generation engine, and evaluation framework are fully controlled within the project.

تحدد هذه الوثيقة خارطة طريق تمتد على مدار 30 يوماً لبناء نموذج لغوي عربي صغير من الصفر. وتشمل نطاق المشروع، والمواصفات التقنية المستهدفة، والمراحل اليومية، والمخرجات المتوقعة، ومعايير الإنجاز، وإجراءات الحد من المخاطر.

يعتمد المشروع على PyTorch ومعمارية Decoder-only Transformer، مع تهيئة جميع أوزان النموذج عشوائياً وتدريبها من البداية، دون الاعتماد على نماذج لغوية مدرّبة مسبقاً أو واجهات خارجية للتشغيل.

يتمثل الهدف في تطوير نموذج لغوي عربي مستقل، تكون جميع مكوناته، بما فيها Tokenizer وخط معالجة البيانات والمعمارية وعملية التدريب ومحرك التوليد وإطار التقييم، منفّذة ومُدارة ضمن المشروع.

### Project Components | مكونات المشروع

- Custom BPE Tokenizer
- Arabic Text Data Pipeline
- Decoder-only Transformer
- Next-Token Prediction Training Pipeline
- Text Generation Engine
- Evaluation Framework
- Streamlit Interface

### Target Specifications | المواصفات التقنية المستهدفة

| Property / الخاصية | Target / القيمة المستهدفة |
|---|---|
| Architecture | Decoder-only Transformer |
| Parameters | Approximately 8–15M |
| Number of Layers | 4 |
| Attention Heads | 4 |
| Embedding Dimension | 256 or 320 / 256 أو 320 |
| Vocabulary Size | 8,192 |
| Context Length | 256 |
| Tokenizer | Custom BPE |
| Framework | PyTorch |
| Precision | FP16/BF16, depending on GPU support / حسب دعم GPU |
| Optimizer | AdamW |
| Training Objective | Causal Language Modeling |

The final parameter count depends on the selected architecture dimensions and vocabulary size. It must be calculated programmatically from the implemented model before training begins, rather than estimated solely from the configuration.

يعتمد العدد النهائي للمعاملات على أبعاد المعمارية المختارة وحجم المفردات. ويجب حسابه برمجياً من النموذج المنفّذ قبل بدء التدريب، بدلاً من الاعتماد على تقديرات نظرية فقط.

---

## 2. Thirty-Day Development Roadmap | خارطة التطوير خلال 30 يوماً

## Week 1: Data & Tokenizer
## الأسبوع الأول: البيانات والـ Tokenizer

**Objective:** Prepare a clean Arabic dataset and implement a reliable tokenizer validated through systematic testing.

**الهدف:** تجهيز مجموعة بيانات عربية نظيفة وتنفيذ Tokenizer موثوق والتحقق من صحته من خلال اختبارات منهجية.

| Day / اليوم | Development Task / المهمة | Deliverable / الناتج |
|---|---|---|
| 1 | Set up Python, PyTorch, and CUDA / إعداد Python وPyTorch وCUDA | Working Environment / بيئة تشغيل سليمة |
| 2 | Create the project structure / إنشاء هيكلية المشروع | Project Skeleton |
| 3 | Select data sources and verify licenses / تحديد مصادر البيانات والتحقق من التراخيص | Data Source Registry |
| 4 | Collect Arabic text / جمع النصوص العربية | Raw Corpus |
| 5 | Normalize text and remove low-quality data / تطبيع النصوص وإزالة البيانات منخفضة الجودة | Clean Corpus |
| 6 | Deduplicate and split the dataset / إزالة التكرار وتقسيم البيانات | Train/Validation Splits |
| 7 | Implement BPE and test encoding / تنفيذ BPE واختبار الترميز | Custom Tokenizer |

### Expected Deliverables | المخرجات المتوقعة بنهاية الأسبوع

- `data/raw/`
- `data/processed/`
- `data/splits/`
- `tokenizer/bpe.py`
- `tokenizer/train_tokenizer.py`
- `tokenizer/tokenizer.json`

### Completion Criteria | معايير الإنجاز

1. Arabic text is read correctly using UTF-8. / قراءة النصوص العربية باستخدام UTF-8 دون أخطاء.
2. Training and validation datasets have no document-level overlap. / عدم وجود تداخل على مستوى الوثائق بين بيانات التدريب والتحقق.
3. Every dataset source and its license are documented. / توثيق مصدر كل مجموعة بيانات والترخيص الخاص بها.
4. Encoding and decoding work correctly on representative test sentences. / نجاح عمليتي Encoding وDecoding على مجموعة من جمل الاختبار.
5. PAD, UNK, BOS, and EOS special tokens are implemented. / تنفيذ الرموز الخاصة PAD وUNK وBOS وEOS.
6. The vocabulary reaches 8,192 tokens, or deviations are documented with technical justification. / وصول حجم المفردات إلى 8,192 رمزاً، أو توثيق أي اختلاف مع توضيح أسبابه التقنية.
7. Compression Ratio and Unknown Token Rate are measured and recorded. / قياس وتوثيق Compression Ratio وUnknown Token Rate.

---

## Week 2: The Transformer
## الأسبوع الثاني: الـ Transformer

**Objective:** Implement a compact GPT-style model from scratch and validate tensor dimensions, mathematical operations, and component behavior at every development stage.

Progression to the next component depends on successful implementation and testing of the current component.

**الهدف:** تنفيذ نموذج GPT صغير من الصفر والتحقق من أبعاد Tensor والعمليات الرياضية وسلوك كل مكوّن في جميع مراحل التطوير.

يعتمد الانتقال إلى المكوّن التالي على نجاح تنفيذ المكوّن الحالي واجتيازه للاختبارات المطلوبة.

| Day / اليوم | Development Task / المهمة | Deliverable / الناتج |
|---|---|---|
| 8 | Design the model configuration / تصميم Model Configuration | `config.py` |
| 9 | Implement token embeddings / تنفيذ Token Embeddings | `embeddings.py` |
| 10 | Implement positional embeddings / تنفيذ Positional Embeddings | Position Embeddings |
| 11 | Implement causal self-attention / تنفيذ Causal Self-Attention | `attention.py` |
| 12 | Implement multi-head attention / تنفيذ Multi-Head Attention | `MultiHeadAttention` |
| 13 | Implement the feed-forward layer and Transformer block / تنفيذ Feed Forward وTransformer Block | `transformer_block.py` |
| 14 | Assemble and test the complete GPT model / تجميع واختبار نموذج GPT | `gpt.py` |

### Expected Deliverables | المخرجات المتوقعة بنهاية الأسبوع

- `model/embeddings.py`
- `model/attention.py`
- `model/transformer_block.py`
- `model/gpt.py`
- `tests/test_model_shapes.py`

### Completion Criteria | معايير الإنجاز

1. The forward pass executes successfully. / تنفيذ Forward Pass بنجاح.
2. Tensor shapes match the model configuration. / تطابق أبعاد Tensor مع إعدادات النموذج.
3. Causal mask tests pass. / اجتياز اختبارات Causal Mask.
4. No future-token information leaks into the prediction of the current token. / منع تسرب معلومات التوكنات المستقبلية إلى التنبؤ بالتوكن الحالي.
5. Backpropagation executes successfully. / نجاح Backpropagation.
6. No NaN or Inf values appear in model weights or gradients. / عدم ظهور قيم NaN أو Inf في الأوزان أو Gradients.
7. The exact parameter count is calculated and recorded. / حساب العدد الدقيق للمعاملات وتوثيقه.
8. No pretrained weights are loaded. / عدم تحميل أي أوزان مدرّبة مسبقاً.

---

## Week 3: Training
## الأسبوع الثالث: التدريب

**Objective:** Train the model on Arabic text while maintaining accurate and reproducible records of training behavior and performance.

**الهدف:** تدريب النموذج على النصوص العربية مع الاحتفاظ بسجلات دقيقة وقابلة لإعادة الإنتاج لسلوك التدريب والأداء.

| Day / اليوم | Development Task / المهمة | Deliverable / الناتج |
|---|---|---|
| 15 | Implement the dataset and sliding windows / تنفيذ Dataset وSliding Windows | `dataset.py` |
| 16 | Configure batching and DataLoader / إعداد Batching وDataLoader | Training Batches |
| 17 | Implement next-token prediction / تنفيذ Next-Token Prediction | Loss Pipeline |
| 18 | Configure AdamW and the learning-rate scheduler / إعداد AdamW وLR Scheduler | Optimizer Configuration |
| 19 | Add mixed precision and gradient clipping / إضافة Mixed Precision وGradient Clipping | Stable Training |
| 20 | Implement checkpointing and logging / تنفيذ Checkpointing وLogging | Checkpoint System |
| 21 | Run the initial training experiment and analyze results / تنفيذ أول تجربة تدريب وتحليل النتائج | First Training Run |

### Expected Deliverables | المخرجات المتوقعة بنهاية الأسبوع

- `training/dataset.py`
- `training/config.py`
- `training/train.py`
- `training/evaluate.py`
- `checkpoints/`
- `runs/`

### Completion Criteria | معايير الإنجاز

1. Training executes successfully on a small batch. / نجاح التدريب على دفعة صغيرة.
2. Training loss shows a decreasing trend. / ظهور اتجاه انخفاض في Training Loss.
3. Validation loss is calculated without updating model weights. / حساب Validation Loss دون تحديث أوزان النموذج.
4. Checkpoints can be saved and reloaded successfully. / إمكانية حفظ Checkpoints واسترجاعها بنجاح.
5. Learning rate, loss, and gradient norm are logged. / تسجيل Learning Rate وLoss وGradient Norm.
6. Tokens per second and peak VRAM usage are recorded. / تسجيل Tokens/sec وأعلى استهلاك للـ VRAM.
7. No NaN values appear during training. / عدم ظهور قيم NaN أثناء التدريب.
8. Training can resume from a saved checkpoint. / إمكانية استكمال التدريب من Checkpoint محفوظ.

---

## Week 4: Evaluation & Release
## الأسبوع الرابع: التقييم والإطلاق

**Objective:** Convert the trained model into a usable local application, evaluate its language-modeling performance, and prepare a documented release.

**الهدف:** تحويل النموذج المدرّب إلى تطبيق محلي قابل للاستخدام، وتقييم أدائه في النمذجة اللغوية، وتجهيز إصدار موثّق.

| Day / اليوم | Development Task / المهمة | Deliverable / الناتج |
|---|---|---|
| 22 | Implement the generation engine / تنفيذ Generation Engine | `generate.py` |
| 23 | Add temperature sampling / إضافة Temperature Sampling | Sampling |
| 24 | Add top-k sampling / إضافة Top-k Sampling | Top-k |
| 25 | Calculate perplexity and analyze results / حساب Perplexity وتحليل النتائج | Evaluation Report |
| 26 | Inspect generated text and analyze errors / مراجعة النصوص المولّدة وتحليل الأخطاء | Error Analysis |
| 27 | Tune generation settings / ضبط إعدادات التوليد | Generation Config |
| 28 | Build the Streamlit interface / بناء واجهة Streamlit | `app.py` |
| 29 | Test the complete system and write documentation / اختبار النظام بالكامل وكتابة التوثيق | System Tests |
| 30 | Freeze and evaluate the final version / تثبيت وتقييم النسخة النهائية | Release v1.0 |

### Expected Deliverables | المخرجات المتوقعة بنهاية المشروع

- `generation/generate.py`
- `evaluation/`
- `app/app.py`
- `README.md`
- `docs/`
- `checkpoints/best.pt`

### Completion Criteria | معايير الإنجاز

1. The model loads successfully from a checkpoint. / تحميل النموذج بنجاح من Checkpoint.
2. The model accepts Arabic text prompts and generates continuations. / استقبال نصوص عربية وتوليد استكمالات لها.
3. Temperature and top-k sampling work correctly. / عمل Temperature وTop-k Sampling بصورة صحيحة.
4. Perplexity is calculated on the held-out test split. / حساب Perplexity على مجموعة الاختبار المستقلة.
5. The Streamlit interface runs locally. / تشغيل واجهة Streamlit محلياً.
6. Runtime inference does not depend on external APIs. / عدم اعتماد التوليد أثناء التشغيل على أي API خارجي.
7. A final performance report is produced. / إعداد تقرير نهائي للأداء.
8. Known model limitations are documented. / توثيق القيود المعروفة للنموذج.

---

## 3. Risk Management | إدارة المخاطر

The following table identifies the main technical risks, their expected effects, and the corresponding mitigation strategies.

يوضح الجدول التالي أبرز المخاطر التقنية المتوقعة وتأثيراتها المحتملة وإجراءات الحد منها.

| Risk / الخطر | Expected Impact / التأثير المحتمل | Mitigation / إجراء المعالجة |
|---|---|---|
| Limited VRAM / محدودية VRAM | CUDA out-of-memory errors | Reduce batch size and use gradient accumulation / تقليل Batch Size واستخدام Gradient Accumulation |
| Poor data quality / ضعف جودة البيانات | Weak text generation | Clean the corpus and inspect real samples / تنقية البيانات ومراجعة عينات فعلية |
| Unstable loss / عدم استقرار Loss | Training instability or failure | Apply gradient clipping and reduce learning rate / استخدام Gradient Clipping وتقليل Learning Rate |
| Overfitting / فرط التعلّم | Poor validation performance | Deduplicate data and monitor validation loss / إزالة التكرار ومراقبة Validation Loss |
| Slow training / بطء التدريب | Failure to meet the schedule | Reduce model size and sequence length / تقليل حجم النموذج وSequence Length |
| Tokenizer bugs / أخطاء Tokenizer | Corrupted or unreadable generated text | Implement round-trip and Unicode tests / تنفيذ اختبارات Round-trip وUnicode |
| Corrupted checkpoint / تلف Checkpoint | Loss of training progress | Save checkpoints regularly and maintain backups / حفظ Checkpoints دورياً والاحتفاظ بنسخ احتياطية |
| Language imbalance / اختلال التوازن اللغوي | Weak performance on specific text categories | Analyze the distribution of data sources / تحليل توزيع مصادر البيانات |
| Unicode issues / مشكلات Unicode | Broken or incorrectly displayed characters | Use UTF-8 and dedicated Arabic text tests / استخدام UTF-8 واختبارات مخصصة للنصوص العربية |
| Data leakage / تسرب البيانات | Misleading evaluation results | Split by document before creating training windows / تقسيم البيانات على مستوى الوثيقة قبل إنشاء نوافذ التدريب |

### VRAM Optimization Procedure | إجراءات التعامل مع محدودية VRAM

When a CUDA out-of-memory error occurs, optimization should follow this sequence:

1. Reduce the micro-batch size.
2. Enable gradient accumulation.
3. Use mixed-precision training.
4. Temporarily reduce the context length.
5. Reduce the embedding dimension or number of Transformer layers.
6. Enable gradient checkpointing if additional memory reduction is required.

عند ظهور خطأ CUDA out-of-memory، تُنفّذ إجراءات تحسين استهلاك الذاكرة بالترتيب التالي:

1. تقليل Micro Batch Size.
2. تفعيل Gradient Accumulation.
3. استخدام Mixed Precision.
4. تقليل Context Length مؤقتاً.
5. تقليل Embedding Dimension أو عدد طبقات Transformer.
6. تفعيل Gradient Checkpointing عند الحاجة إلى تقليل إضافي لاستهلاك الذاكرة.

**Optimization Principle | مبدأ التحسين**

Only one configuration change should be introduced at a time, and its effect must be recorded. Changing multiple variables simultaneously makes it difficult to identify which modification improved performance or resolved the issue.

يجب إجراء تغيير واحد فقط في إعدادات النموذج في كل تجربة، مع تسجيل أثره. فتغيير عدة متغيرات في الوقت نفسه يجعل تحديد التعديل الذي حسّن الأداء أو عالج المشكلة أمراً صعباً.

---

## 4. Project Success Criteria | معايير نجاح المشروع

The project is considered successful when the following technical and operational conditions are satisfied:

يُعد المشروع ناجحاً عند استيفاء الشروط التقنية والتشغيلية التالية:

- The model operates entirely from randomly initialized weights, without relying on a pretrained language model. / يعمل النموذج انطلاقاً من أوزان مهيأة عشوائياً، دون الاعتماد على نموذج لغوي مدرّب مسبقاً.
- The tokenizer performs encoding and decoding correctly. / ينفّذ Tokenizer عمليتي الترميز وفك الترميز بصورة صحيحة.
- The model learns next-token prediction through training. / يتعلم النموذج مهمة Next-Token Prediction من خلال التدريب.
- Validation loss performs better than an appropriate baseline. / يحقق Validation Loss أداءً أفضل من Baseline مناسب.
- The attention mechanism passes causal masking tests without future-token leakage. / يجتاز Attention اختبارات Causal Masking دون تسرب معلومات مستقبلية.
- Training can be resumed from a saved checkpoint. / يمكن استكمال التدريب انطلاقاً من Checkpoint محفوظ.
- Text generation runs locally. / يعمل توليد النصوص محلياً.
- Evaluation reports and experiments are reproducible. / تكون تقارير التقييم والتجارب قابلة لإعادة الإنتاج والتحقق.

### Final Project Outcome | النتيجة النهائية للمشروع

The expected outcome is a compact, independently implemented Arabic language model with a complete development and inference pipeline. The final release should include the trained checkpoint, tokenizer files, model configuration, evaluation results, generation interface, and technical documentation.

تتمثل النتيجة النهائية المتوقعة في نموذج لغوي عربي صغير، منفّذ بصورة مستقلة، مع خط معالجة متكامل للتطوير والاستدلال. ويجب أن يتضمن الإصدار النهائي Checkpoint النموذج المدرّب، وملفات Tokenizer، وإعدادات المعمارية، ونتائج التقييم، وواجهة التوليد، والتوثيق التقني.

