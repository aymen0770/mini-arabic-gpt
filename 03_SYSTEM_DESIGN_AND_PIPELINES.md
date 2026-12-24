# Mini Arabic GPT — System Design and Pipelines
# تصميم نظام Mini Arabic GPT وخطوط المعالجة

## Document Purpose | الغرض من الوثيقة

This document defines the internal system design of Mini Arabic GPT, including module responsibilities, interface contracts, data processing, tokenizer construction, training, evaluation, and experiment management.

تحدد هذه الوثيقة التصميم الداخلي لنظام Mini Arabic GPT، بما يشمل مسؤوليات الوحدات، وعقود الواجهات، ومعالجة البيانات، وبناء أداة التجزئة، والتدريب، والتقييم، وإدارة التجارب.

---

## 1. System Objectives | أهداف النظام

### English

The system design establishes clear responsibilities for each module and defines how the components interact throughout the development and execution lifecycle.

The architecture follows the principle of separation of concerns:

- The data layer operates independently of the model implementation.
- The tokenizer has no dependency on the training engine.
- The model does not perform file access or data persistence.
- The training engine is the sole component responsible for updating model parameters.
- The evaluation engine performs measurements without modifying model parameters.
- The generation engine manages sampling strategies and text generation.

### العربية

يحدد التصميم مسؤوليات واضحة لكل وحدة، ويوضح آلية تفاعل المكونات خلال مراحل التطوير والتشغيل.

تعتمد البنية على مبدأ فصل المسؤوليات:

- تعمل طبقة البيانات بصورة مستقلة عن تنفيذ النموذج.
- لا تعتمد أداة التجزئة على Training Engine.
- لا يتولى النموذج قراءة الملفات أو حفظ البيانات.
- يُعد Training Engine المكوّن الوحيد المسؤول عن تحديث معاملات النموذج.
- ينفّذ Evaluation Engine عمليات القياس دون تعديل معاملات النموذج.
- يتولى Generation Engine إدارة استراتيجيات أخذ العينات وتوليد النصوص.

---

## 2. Project Directory Structure | هيكلية المشروع

```text
mini-arabic-gpt/
│
├── configs/
│   ├── model.yaml
│   ├── training.yaml
│   └── data.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── metadata/
│
├── tokenizer/
│   ├── __init__.py
│   ├── bpe.py
│   ├── train_tokenizer.py
│   ├── arabic_normalizer.py
│   ├── tokenizer.py
│   └── tokenizer.json
│
├── model/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── attention.py
│   ├── feed_forward.py
│   ├── transformer_block.py
│   ├── gpt.py
│   └── initialization.py
│
├── training/
│   ├── __init__.py
│   ├── dataset.py
│   ├── dataloader.py
│   ├── optimizer.py
│   ├── scheduler.py
│   ├── trainer.py
│   ├── checkpoint.py
│   └── train.py
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── perplexity.py
│   ├── generation_eval.py
│   └── error_analysis.py
│
├── generation/
│   ├── __init__.py
│   ├── sampler.py
│   └── generate.py
│
├── app/
│   └── app.py
│
├── scripts/
│   ├── collect_data.py
│   ├── clean_data.py
│   ├── split_data.py
│   └── tokenize_corpus.py
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_attention.py
│   ├── test_model.py
│   └── test_checkpoint.py
│
├── checkpoints/
│
├── logs/
│
├── docs/
│   ├── 01_PROJECT_PLAN_30_DAYS.md
│   ├── 02_SYSTEM_ARCHITECTURE.md
│   ├── 03_SYSTEM_DESIGN_AND_PIPELINES.md
│   └── 04_ADR_AND_TRADEOFFS.md
│
├── requirements.txt
├── main.py
└── README.md
```

---

## 3. Module Responsibilities | مسؤوليات الوحدات

### 3.1 Tokenizer Module | وحدة التجزئة

**English**

The Tokenizer module manages Arabic text normalization and subword tokenization. Its responsibilities include:

- Arabic text normalization.
- Vocabulary construction.
- BPE training.
- Text encoding.
- Token decoding.
- Saving and loading tokenizer artifacts.

**العربية**

تتولى وحدة Tokenizer معالجة النصوص العربية وتجهيزها للتجزئة إلى وحدات فرعية. وتشمل مسؤولياتها:

- تطبيع النصوص العربية.
- بناء المفردات.
- تدريب خوارزمية BPE.
- ترميز النصوص.
- فك ترميز الرموز.
- حفظ ملفات Tokenizer وتحميلها.

**Proposed Interface | الواجهة المقترحة**

```python
class BPETokenizer:

    def train(self, texts, vocab_size):
        pass

    def encode(self, text):
        pass

    def decode(self, token_ids):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass
```

This interface defines the expected public API. It is a design specification rather than a completed implementation.

تحدد هذه الواجهة الوظائف العامة المتوقعة للوحدة، وتمثل مواصفة تصميمية وليست تنفيذاً نهائياً.

### 3.2 Data Module | وحدة البيانات

**English**

The Data module handles dataset preparation and delivery. Its responsibilities include:

- Reading source files.
- Loading documents and text records.
- Converting text into token IDs.
- Constructing training windows.
- Producing input and target sequences.

**العربية**

تتولى وحدة البيانات تجهيز مجموعات البيانات وتوفيرها لبقية النظام. وتشمل مسؤولياتها:

- قراءة ملفات المصادر.
- تحميل الوثائق والسجلات النصية.
- تحويل النصوص إلى Token IDs.
- إنشاء نوافذ التدريب.
- إنتاج تسلسلات الإدخال والأهداف.

### 3.3 Model Module | وحدة النموذج

**English**

The Model module implements the neural network architecture and its forward computation. It contains:

- Token and positional embeddings.
- Self-attention.
- Feed-forward networks.
- Transformer blocks.
- Final LayerNorm.
- Language modeling head.

The model is responsible for transforming input token IDs into prediction logits. File handling, checkpoint persistence, and generation policies remain outside this module.

**العربية**

تتولى وحدة Model تنفيذ بنية الشبكة العصبية وعمليات Forward Pass. وتتضمن:

- Token Embeddings وPositional Embeddings.
- Self-Attention.
- Feed-Forward Networks.
- Transformer Blocks.
- Final LayerNorm.
- Language Modeling Head.

تتمثل مسؤولية النموذج في تحويل Token IDs إلى Prediction Logits. أما إدارة الملفات وحفظ Checkpoints وسياسات التوليد فتبقى خارج هذه الوحدة.

**Proposed Interface | الواجهة المقترحة**

```python
class MiniArabicGPT:

    def forward(self, input_ids, targets=None):
        pass

    def generate(self, input_ids, max_new_tokens):
        pass
```

The `forward` method represents the core model interface. The `generate` method is shown as a possible convenience interface, but generation policies and sampling logic belong to the Generation module.

تمثل `forward` الواجهة الأساسية للنموذج. أما `generate` فهي واجهة اختيارية لتسهيل الاستخدام، بينما تبقى سياسات التوليد ومنطق أخذ العينات ضمن Generation Engine.

### 3.4 Training Module | وحدة التدريب

**English**

The Training module controls the complete optimization process. Its responsibilities include:

- Managing training iterations.
- Configuring and executing the optimizer.
- Computing the training loss.
- Running backpropagation.
- Applying gradient clipping.
- Managing checkpoint creation.
- Recording training logs and metrics.

**العربية**

تدير وحدة Training عملية تحسين النموذج بالكامل. وتشمل مسؤولياتها:

- إدارة خطوات التدريب.
- إعداد وتشغيل Optimizer.
- حساب Training Loss.
- تنفيذ Backpropagation.
- تطبيق Gradient Clipping.
- إدارة إنشاء Checkpoints.
- تسجيل سجلات التدريب والمقاييس.

### 3.5 Evaluation Module | وحدة التقييم

**English**

The Evaluation module measures model performance without changing model parameters. Its responsibilities include:

- Validation loss calculation.
- Perplexity calculation.
- Token-level metrics.
- Generation quality analysis.
- Experiment comparison.
- Error analysis.

**العربية**

تتولى وحدة Evaluation قياس أداء النموذج دون تعديل معاملاته. وتشمل مسؤولياتها:

- حساب Validation Loss.
- حساب Perplexity.
- قياس Token-level Metrics.
- تحليل جودة النصوص المولدة.
- مقارنة التجارب.
- تحليل الأخطاء.

### 3.6 Application Module | وحدة التطبيق

**English**

The Application module provides the local user interface for model inference. Its responsibilities include:

- Loading a trained checkpoint.
- Receiving user prompts.
- Configuring generation parameters.
- Calling the Generation module.
- Displaying generated text.

**العربية**

توفر وحدة Application واجهة الاستخدام المحلية لتنفيذ Inference. وتشمل مسؤولياتها:

- تحميل Checkpoint مدرّب.
- استقبال Prompts.
- ضبط إعدادات التوليد.
- استدعاء Generation Module.
- عرض النصوص الناتجة.

---

## 4. Module Contracts | عقود الاتصال بين الوحدات

### 4.1 Interface Contracts | عقود الواجهات

**English**

Each module communicates through explicitly defined interfaces. Internal implementation details remain encapsulated within the owning module.

**العربية**

تتواصل الوحدات من خلال واجهات محددة بوضوح، مع إبقاء تفاصيل التنفيذ الداخلية ضمن الوحدة المسؤولة عنها.

| From / المصدر | To / المستقبل | Contract / العقد |
|---|---|---|
| Normalizer | BPE | Unicode Text |
| BPE | Dataset | List[int] |
| Dataset | DataLoader | Input/Target Tensors |
| DataLoader | Model | Long Tensor [B,T] |
| Model | Trainer | Logits [B,T,V] |
| Model | Evaluator | Logits and Targets |
| Trainer | Checkpoint | Model/Optimizer State |
| Checkpoint | Generator | Model State |
| Tokenizer | Generator | Encode/Decode |
| Generator | Streamlit | Generated String |

### 4.2 Interface Rules | قواعد الواجهات

1. All token ID tensors use `torch.long`.
   جميع Tensor IDs تستخدم النوع `torch.long`.

2. All text data uses UTF-8 encoding.
   جميع البيانات النصية تستخدم ترميز UTF-8.

3. Configurations are stored in reusable, version-controlled formats.
   تُحفظ Configurations بصيغ قابلة لإعادة الاستخدام وإدارة الإصدارات.

4. The vocabulary remains immutable after training begins.
   يبقى Vocabulary ثابتاً بعد بدء التدريب.

5. The model architecture remains consistent across checkpoints belonging to the same experiment.
   تبقى بنية النموذج متطابقة بين Checkpoints التابعة للتجربة نفسها.

6. Every checkpoint is associated with a specific tokenizer version.
   يرتبط كل Checkpoint بإصدار محدد من Tokenizer.

7. Every experiment records its seed, hyperparameters, and data manifest.
   تسجل كل تجربة Seed وHyperparameters وData Manifest الخاصة بها.

---

## 5. Data Pipeline | خط معالجة البيانات

### 5.1 Data Sources | مصادر البيانات

**English**

The training corpus should contain a diverse collection of Arabic texts obtained from licensed sources or sources distributed under clearly defined terms.

**العربية**

ينبغي أن تتضمن مجموعة التدريب نصوصاً عربية متنوعة من مصادر مرخصة أو مصادر تخضع لشروط استخدام وتوزيع واضحة.

| Type / النوع | Purpose / الغرض |
|---|---|
| Arabic books / كتب عربية | Building language patterns / بناء الأنماط اللغوية |
| Articles / مقالات | Sentence variety / تنوع الجمل |
| Educational content / محتوى تعليمي | Definitions and explanations / التعريفات والشروحات |
| Scientific texts / نصوص علمية | Terminology / المصطلحات |
| Licensed news / أخبار مرخصة | News-style patterns / الأنماط الإخبارية |
| General texts / نصوص عامة | Variety of expression / تنوع التعبير |

The following metadata should be recorded for every source:

يجب تسجيل البيانات الوصفية التالية لكل مصدر:

```text
source_id
source_name
source_url
license
collection_date
document_count
raw_size
processing_status
```

Access to a text does not automatically grant permission to redistribute it or use it commercially. Licensing conditions must be verified before including a source in the corpus.

لا تعني إمكانية الوصول إلى النص امتلاك الحق في إعادة توزيعه أو استخدامه تجارياً. يجب التحقق من شروط الترخيص قبل إدراج أي مصدر ضمن Corpus.

### 5.2 Arabic Text Normalization | تطبيع النص العربي

**English**

Arabic text contains orthographic variations that can affect tokenization and vocabulary distribution. Important examples include:

- Alef variants: أ، إ، آ.
- Ya and Alef Maqsura: ي، ى.
- Ta Marbuta and Ha: ة، ه.
- Diacritics.
- Tatweel.
- Punctuation.
- Repeated whitespace.

**العربية**

تحتوي النصوص العربية على اختلافات كتابية تؤثر في Tokenization وتوزيع المفردات. ومن أبرز الأمثلة:

- أشكال الألف: أ، إ، آ.
- الياء والألف المقصورة: ي، ى.
- التاء المربوطة والهاء: ة، ه.
- التشكيل.
- التطويل.
- علامات الترقيم.
- المسافات المتكررة.

#### Normalization Policy | سياسة التطبيع

The normalization policy must be configurable and explicitly documented. Transformations are divided into three categories.

يجب أن تكون سياسة التطبيع قابلة للتكوين وموثقة بوضوح. وتنقسم التحويلات إلى ثلاث فئات.

**A. Safe Normalization | التطبيع الآمن**

- Unicode normalization / تطبيع Unicode.
- Removing tatweel / إزالة التطويل.
- Unifying whitespace / توحيد المسافات.
- Removing unnecessary invisible characters / إزالة المحارف غير المرئية غير الضرورية.
- Handling empty lines / معالجة الأسطر الفارغة.

**B. Optional Arabic Normalization | التطبيع العربي الاختياري**

- Unifying alef forms / توحيد أشكال الألف.
- Handling alef maqsura / معالجة الألف المقصورة.
- Removing or preserving diacritics according to corpus experiments / إزالة التشكيل أو الاحتفاظ به وفق نتائج تجارب البيانات.

**C. Preservation Rules | قواعد الحفاظ على النص**

- Preserve hamzas in the baseline configuration.
  الاحتفاظ بالهمزات في الإعداد الأساسي.

- Do not automatically convert ة into ه.
  عدم تحويل التاء المربوطة تلقائياً إلى هاء.

- Preserve punctuation unless a documented processing requirement justifies its removal.
  الاحتفاظ بعلامات الترقيم ما لم توجد حاجة معالجة موثقة لإزالتها.

- Do not remove numbers or Latin terms indiscriminately.
  عدم حذف الأرقام أو المصطلحات اللاتينية بصورة عشوائية.

Raw source files must remain unchanged. Normalized data is stored separately to preserve traceability and allow alternative preprocessing experiments.

يجب الاحتفاظ بملفات Raw دون تعديل، مع تخزين البيانات المطَبّعة بصورة منفصلة لضمان إمكانية تتبع المصادر وإجراء تجارب معالجة بديلة.

### 5.3 Deduplication | إزالة التكرار

**English**

Duplicate documents can increase overfitting and distort validation metrics. The deduplication process consists of:

1. Exact deduplication using document hashes.
2. Removing documents that become identical after normalization.
3. Detecting near-duplicates when required.
4. Preserving the source ID associated with every document.

Deduplication must be completed before the train/validation split.

**العربية**

يمكن أن يؤدي تكرار الوثائق إلى زيادة Overfitting والتأثير سلباً في دقة Validation Metrics. وتتضمن عملية إزالة التكرار:

1. إزالة التكرار التام باستخدام Hash للوثائق.
2. حذف الوثائق التي تصبح متطابقة بعد التطبيع.
3. اكتشاف التكرار شبه المتطابق عند الحاجة.
4. الاحتفاظ بمعرّف المصدر المرتبط بكل وثيقة.

يجب إكمال Deduplication قبل تنفيذ Train/Validation Split.

### 5.4 Dataset Splitting | تقسيم البيانات

| Split | Ratio / النسبة |
|---|---:|
| Train | 95% |
| Validation | 5% |
| Test | A separate set if possible / مجموعة منفصلة إن أمكن |

**English**

Data splitting should occur at the document level rather than the sentence or training-window level. This prevents segments of the same document from appearing in multiple splits.

The test set must remain isolated throughout development and must not be used for hyperparameter tuning or model selection.

**العربية**

يجب تنفيذ تقسيم البيانات على مستوى الوثائق بدلاً من مستوى الجمل أو Training Windows. ويمنع ذلك ظهور أجزاء من الوثيقة نفسها في أكثر من Split.

يجب إبقاء Test Set معزولة طوال مرحلة التطوير، وعدم استخدامها في ضبط Hyperparameters أو اختيار النموذج.

---

## 6. Custom BPE Tokenizer | أداة BPE المخصصة

### 6.1 Objective | الهدف

**English**

The tokenizer uses Byte Pair Encoding to construct a project-specific subword vocabulary. The implementation is trained from the project corpus without relying on pretrained tokenizer weights or vocabularies.

**العربية**

تستخدم أداة Tokenizer خوارزمية Byte Pair Encoding لبناء Subword Vocabulary مخصصة للمشروع. ويتم تدريبها باستخدام Corpus الخاص بالمشروع دون الاعتماد على أوزان أو مفردات Tokenizer مدرّبة مسبقاً.

### 6.2 Special Tokens | الرموز الخاصة

| Token | Assigned ID / المعرّف |
|---|---:|
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

These IDs are reserved before tokenizer training and remain fixed across the corresponding experiment.

يتم حجز هذه المعرّفات قبل تدريب Tokenizer، وتبقى ثابتة طوال التجربة المرتبطة بها.

### 6.3 BPE Training Process | عملية تدريب BPE

The initial representation is based on characters:

يعتمد التمثيل الأولي على المحارف:

```text
ا ل ل غ ة
ا ل ع ر ب ي ة
```

The training procedure follows these steps:

تتبع عملية التدريب الخطوات التالية:

1. Build the initial character representation.
   بناء التمثيل الأولي للمحارف.

2. Count adjacent pair frequencies.
   حساب تكرار الأزواج المتجاورة.

3. Select the most frequent pair.
   اختيار الزوج الأكثر تكراراً.

4. Merge the selected pair.
   دمج الزوج المحدد.

5. Store the merge operation.
   حفظ عملية الدمج.

6. Recalculate pair frequencies.
   إعادة حساب تكرارات الأزواج.

7. Repeat until the target vocabulary size is reached.
   تكرار العملية حتى الوصول إلى Vocabulary Size المستهدف.

**Illustrative Example | مثال توضيحي**

```text
ا + ل = ال
ع + ر = عر
ع + ر + ب = عرب
```

The examples illustrate the merging concept and do not represent guaranteed merge sequences.

توضح الأمثلة فكرة الدمج فقط، ولا تمثل بالضرورة تسلسلاً فعلياً لعمليات الدمج أثناء التدريب.

### 6.4 Tokenizer Artifacts | ملفات Tokenizer

The tokenizer artifact must contain:

يجب أن يحتوي ملف Tokenizer على:

- Vocabulary.
- Merge Rules.
- Special Token IDs.
- Normalization Configuration.
- Tokenizer Version.
- Training Corpus Manifest.
- Vocabulary Size.

### 6.5 Encoding Contract | عقد الترميز

```text
Input:
"اللغة العربية جميلة"

Output:
[ID_1, ID_2, ID_3, ID_4]
```

The output IDs are illustrative placeholders. Actual IDs depend on the trained vocabulary and merge rules.

المعرّفات المعروضة توضيحية، وتعتمد المعرّفات الفعلية على Vocabulary وقواعد الدمج الناتجة عن التدريب.

### 6.6 Decoding Contract | عقد فك الترميز

```text
Token IDs
    |
    v
Vocabulary Lookup
    |
    v
Subword Reconstruction
    |
    v
Arabic Text
```

### 6.7 Tokenizer Tests | اختبارات Tokenizer

**Round-trip Test | اختبار الاسترجاع**

```text
decode(encode(text)) == normalized_text
```

The test suite must cover:

يجب أن تشمل مجموعة الاختبارات:

- Arabic letters / الحروف العربية.
- Hamzas / الهمزات.
- Diacritics / التشكيل.
- Digits / الأرقام.
- Punctuation / علامات الترقيم.
- Mixed Arabic and English text / النصوص المختلطة بالعربية والإنجليزية.
- Empty text / النصوص الفارغة.
- Unicode edge cases / حالات Unicode الخاصة.

**Evaluation Metrics | مقاييس التقييم**

| Metric | Purpose / الغرض |
|---|---|
| Vocabulary Size | Dictionary size / حجم القاموس |
| Unknown Rate | Rate of unknown tokens / معدل الرموز غير المعروفة |
| Tokens per Character | Tokenization efficiency / كفاءة التجزئة |
| Compression Ratio | Text compression / ضغط النص |
| Round-trip Accuracy | Reconstruction integrity / سلامة الاسترجاع |

### 6.8 Unknown Character Handling | معالجة المحارف غير المعروفة

**English**

The tokenizer must define an explicit fallback strategy for characters outside its vocabulary. Relying exclusively on UNK can result in irreversible information loss when processing unseen text.

A Unicode-aware character fallback or byte-level fallback provides a more robust alternative. The selected strategy must be compatible with the tokenizer's encoding and decoding implementations.

**العربية**

يجب أن تحدد أداة Tokenizer استراتيجية واضحة للتعامل مع المحارف غير الموجودة في Vocabulary. فالاعتماد الكامل على UNK قد يؤدي إلى فقدان معلومات لا يمكن استرجاعها عند معالجة نصوص جديدة.

يوفر Unicode-aware Character Fallback أو Byte-level Fallback حلاً أكثر موثوقية. ويجب أن تكون الاستراتيجية المختارة متوافقة مع آليات Encoding وDecoding في Tokenizer.

---

## 7. Training Pipeline | خط معالجة التدريب

### 7.1 Next Token Prediction | توقع الرمز التالي

The training objective is autoregressive next-token prediction.

يعتمد هدف التدريب على التنبؤ التلقائي بالرمز التالي.

Given the token sequence:

عند توفير سلسلة الرموز التالية:

```text
[A, B, C, D, E, F]
```

The input and target sequences are constructed as follows:

يتم بناء Input وTarget كما يلي:

```text
Input:
[A, B, C, D, E]

Target:
[B, C, D, E, F]
```

Each input position is trained to predict the next token in the sequence.

يتم تدريب كل موضع في Input على توقع الرمز التالي له في التسلسل.

### 7.2 Sliding Windows | النوافذ المنزلقة

The baseline configuration uses:

تعتمد الإعدادات الأساسية على:

```text
Context Length = 256
Stride = 256
```

A smaller stride can be evaluated experimentally to increase window overlap. This increases the number of training examples and may introduce additional repetition.

يمكن اختبار Stride أصغر لزيادة التداخل بين النوافذ. يؤدي ذلك إلى زيادة عدد عينات التدريب، وقد يضيف قدراً أكبر من التكرار.

**Dataset Construction | بناء Dataset**

Documents are converted into logically independent token streams. A training window must not cross from one document into another without an EOS token or an explicit separator.

The preferred baseline uses EOS to separate documents while preserving strict separation between dataset splits.

تُحوّل الوثائق إلى Token Streams مستقلة منطقياً. ويجب ألا تنتقل Training Window من نهاية وثيقة إلى بداية وثيقة أخرى دون EOS أو فاصل صريح.

يعتمد الإعداد الأساسي على استخدام EOS للفصل بين الوثائق، مع الحفاظ على الفصل الكامل بين Dataset Splits.

### 7.3 Batch Construction | بناء Batches

```text
Input  = [B, 256]
Target = [B, 256]
```

Initial experiments should use a small micro-batch size, such as 4 or 8. The batch size can be increased after measuring GPU memory consumption.

يُفضّل استخدام Micro Batch Size صغير في التجارب الأولية، مثل 4 أو 8. ويمكن زيادة الحجم بعد قياس استهلاك GPU Memory.

### 7.4 Loss Function | دالة الخسارة

The training objective uses Cross Entropy Loss:

تعتمد عملية التدريب على Cross Entropy Loss:

```text
Loss = CE(Logits, Targets)
```

**Tensor Shapes | أبعاد Tensors**

```text
Logits:
[B, 256, 8192]

Targets:
[B, 256]
```

Before loss calculation, logits and targets are reshaped:

قبل حساب Loss، تتم إعادة تشكيل Logits وTargets:

```text
Logits:
[B × 256, 8192]

Targets:
[B × 256]
```

Loss computation should use FP32 or another numerically stable precision, even when the forward pass uses mixed precision.

يجب حساب Loss باستخدام FP32 أو دقة عددية مستقرة مناسبة، حتى عند تنفيذ Forward Pass باستخدام Mixed Precision.

### 7.5 Optimizer | خوارزمية التحسين

The baseline optimizer is AdamW:

تعتمد الإعدادات الأساسية على AdamW:

```text
Learning Rate = 3e-4
Betas = (0.9, 0.95)
Weight Decay = 0.1
```

Weight decay is excluded from bias parameters and LayerNorm parameters through separate optimizer parameter groups.

يتم استثناء Bias Parameters وLayerNorm Parameters من Weight Decay باستخدام مجموعات معاملات منفصلة داخل Optimizer.

### 7.6 Learning Rate Schedule | جدول معدل التعلم

The learning rate schedule consists of a warmup phase followed by cosine decay.

يتكون جدول معدل التعلم من مرحلة Warmup تليها مرحلة Cosine Decay.

```text
Learning Rate
      |
      |       /\
      |      /  \
      |     /    \
      |    /      \____
      |___/______________ Training Steps
         Warmup  Decay
```

**Configuration | الإعدادات**

- Warmup: 5% of total training steps.
  Warmup: نسبة 5% من إجمالي Training Steps.

- Cosine decay after warmup.
  تطبيق Cosine Decay بعد Warmup.

- Minimum learning rate: a small fraction of the peak learning rate.
  Minimum LR: نسبة صغيرة من Peak Learning Rate.

### 7.7 Mixed Precision | الدقة المختلطة

Precision selection depends on GPU hardware capabilities and numerical stability requirements.

يعتمد اختيار Precision على إمكانيات GPU ومتطلبات الاستقرار العددي.

| Precision | Use / الاستخدام |
|---|---|
| FP32 | Stable baseline / Baseline مستقر |
| FP16 | Supported GPUs / وحدات GPU المدعومة |
| BF16 | Hardware-supported environments / البيئات التي تدعم Hardware المناسب |
| TF32 | Accelerating selected FP32 operations on supported NVIDIA GPUs / تسريع بعض عمليات FP32 على NVIDIA المدعومة |

For FP16 training, GradScaler should be used when required to reduce gradient underflow.

في حالة التدريب باستخدام FP16، يتم استخدام GradScaler عند الحاجة لتقليل مشكلات Gradient Underflow.

### 7.8 Gradient Accumulation | تجميع التدرجات

Gradient accumulation enables larger effective batch sizes when GPU memory is limited.

يسمح Gradient Accumulation باستخدام Effective Batch Size أكبر عند محدودية GPU Memory.

```text
Effective Batch Size =
Micro Batch Size × Accumulation Steps
```

**Example | مثال**

```text
Micro Batch = 4
Accumulation = 8

Effective Batch = 32
```

The following execution rules apply:

تُطبق قواعد التنفيذ التالية:

- Divide the loss by the number of accumulation steps before calling backward.
  تقسيم Loss على عدد Accumulation Steps قبل استدعاء Backward.

- Execute the optimizer step after all accumulation steps have completed.
  تنفيذ Optimizer Step بعد اكتمال جميع خطوات التجميع.

### 7.9 Gradient Clipping | تحديد التدرجات

```text
Max Grad Norm = 1.0
```

Gradient clipping is applied after backpropagation and before the optimizer step. When mixed precision is enabled, gradients must be unscaled before clipping.

يتم تطبيق Gradient Clipping بعد Backpropagation وقبل Optimizer Step. وعند استخدام Mixed Precision، يجب تنفيذ Unscale قبل تطبيق Gradient Clipping.

### 7.10 Checkpointing | حفظ نقاط الاستعادة

Each training checkpoint must preserve the state required to resume or reproduce the experiment.

يجب أن يحفظ كل Checkpoint الحالة اللازمة لاستئناف التجربة أو إعادة إنتاج نتائجها.

```text
model_state_dict
optimizer_state_dict
scheduler_state_dict
scaler_state_dict
global_step
epoch
best_val_loss
random_states
model_config
training_config
tokenizer_version
data_manifest
```

Two checkpoint categories are maintained:

يتم الاحتفاظ بنوعين من Checkpoints:

- `latest.pt`: The most recent training state.
  آخر حالة تدريب محفوظة.

- `best.pt`: The checkpoint with the best validation loss.
  Checkpoint الذي حقق أفضل Validation Loss.

Checkpoint writes should be performed safely. The recommended approach is to write to a temporary file and then replace the destination atomically whenever the filesystem supports it.

يجب تنفيذ حفظ Checkpoints بطريقة آمنة. وتتمثل الطريقة الموصى بها في الكتابة إلى ملف مؤقت، ثم استبدال الملف المستهدف بصورة ذرية متى كان نظام الملفات يدعم ذلك.

---

## 8. Monitoring and Evaluation | المراقبة والتقييم

### 8.1 Training Metrics | مقاييس التدريب

The training process records the following metrics:

تسجل عملية التدريب المقاييس التالية:

| Metric | Description / الوصف |
|---|---|
| Training Loss | Training loss / خسارة التدريب |
| Validation Loss | Validation loss / خسارة التحقق |
| Perplexity | Prediction quality / جودة التوقع |
| Learning Rate | Learning rate / معدل التعلم |
| Gradient Norm | Gradient size / حجم التدرجات |
| Tokens/sec | Training speed / سرعة التدريب |
| Peak VRAM | Peak memory use / أعلى استهلاك للذاكرة |
| Step Time | Time per step / زمن الخطوة |

### 8.2 Perplexity | مقياس الحيرة

Perplexity is calculated from the mean token-level cross entropy:

تُحسب Perplexity اعتماداً على متوسط Cross Entropy على مستوى الرموز:

```text
Perplexity = exp(Mean Cross Entropy)
```

The tokenizer and text preprocessing configuration must remain identical across evaluations to ensure valid comparisons.

يجب استخدام Tokenizer وإعدادات معالجة النصوص نفسها في جميع عمليات التقييم لضمان صحة المقارنات.

### 8.3 Evaluation Protocol | بروتوكول التقييم

1. Run validation periodically during training.
   تنفيذ Validation بصورة دورية أثناء التدريب.

2. Preserve the checkpoint with the best validation result.
   الاحتفاظ بـ Checkpoint الذي يحقق أفضل نتيجة Validation.

3. Use validation results for hyperparameter selection.
   استخدام نتائج Validation لاختيار Hyperparameters.

4. Perform a final evaluation on the test set after development is complete.
   تنفيذ التقييم النهائي على Test Set بعد اكتمال التطوير.

5. Record experiment configurations and evaluation results.
   تسجيل إعدادات التجربة ونتائج التقييم.

A decreasing training loss alone is insufficient evidence of model quality.

لا يُعد انخفاض Training Loss وحده دليلاً كافياً على جودة النموذج.

### 8.4 Generation Evaluation | تقييم التوليد

Generation evaluation covers the following capabilities:

يشمل تقييم التوليد القدرات التالية:

- Sentence completion / تكملة الجمل.
- Short paragraph generation / توليد فقرات قصيرة.
- Punctuation handling / التعامل مع علامات الترقيم.
- Linguistic coherence / الترابط اللغوي.
- Repetition detection / اكتشاف التكرار غير المرغوب.
- Invalid token detection / اكتشاف الرموز غير الصالحة.
- Context length compliance / الالتزام بحدود Context Length.

Human evaluation can also be incorporated using a representative sample of generated outputs.

يمكن أيضاً إضافة تقييم بشري باستخدام عينة ممثلة من النصوص المولدة.

### 8.5 Success Criteria | معايير النجاح

A fixed perplexity target is not defined in advance because meaningful comparisons require an identical corpus, tokenizer, and evaluation procedure.

لا يتم تحديد Perplexity مستهدفة بصورة مسبقة، لأن المقارنات الموثوقة تتطلب استخدام Corpus وTokenizer وإجراءات تقييم متطابقة.

Operational success is measured using the following criteria:

يتم قياس النجاح التشغيلي باستخدام المعايير التالية:

| Area / المجال | Success Criterion / معيار النجاح |
|---|---|
| Tokenizer | Round-trip tests pass |
| Model | Forward/Backward pass works |
| Attention | No future leakage |
| Training | Stable finite loss |
| Validation | Better than a baseline / أفضل من Baseline |
| Checkpoint | Successful restore |
| Generation | Valid token sequence |
| Application | Local inference works |

---

## 9. Experiment Management | إدارة التجارب

Every experiment must have a unique identifier and a recorded configuration. This enables reproducibility and facilitates comparison between model versions.

يجب أن تحمل كل تجربة معرّفاً فريداً وإعدادات موثقة، مما يتيح إعادة إنتاج النتائج وتسهيل المقارنة بين إصدارات النموذج.

**Example Experiment Configuration | مثال لإعدادات تجربة**

```text
experiment_id:
mini_arabic_gpt_v001

seed:
42

model:
4 layers
4 heads
320 embedding dimension

context_length:
256

vocab_size:
8192

optimizer:
AdamW

learning_rate:
0.0003

dataset_version:
arabic_corpus_v001

tokenizer_version:
bpe_v001
```

Experiment results should be recorded in CSV or JSON format. TensorBoard is used to visualize training curves and monitor metric changes.

يُفضّل تسجيل نتائج التجارب باستخدام CSV أو JSON، مع استخدام TensorBoard لعرض منحنيات التدريب ومراقبة تغير المقاييس.

---

## 10. Operational Rules | مبادئ التشغيل

The following rules define the operational constraints of the system:

تحدد القواعد التالية الضوابط التشغيلية للنظام:

1. The tokenizer vocabulary must not change after training begins.
   يجب عدم تغيير Tokenizer Vocabulary بعد بدء التدريب.

2. Model configuration must remain compatible when resuming from a checkpoint.
   يجب الحفاظ على توافق Model Configuration عند استئناف Checkpoint.

3. The test set must remain untouched during development.
   يجب عدم استخدام Test Set أثناء التطوير.

4. All data sources must be documented and traceable.
   يجب توثيق جميع مصادر البيانات وإمكانية تتبعها.

5. Training data must not be stored inside model checkpoints.
   يجب عدم تخزين بيانات التدريب داخل Model Checkpoints.

6. Model quality must not be assessed using training loss alone.
   يجب عدم تقييم جودة النموذج بالاعتماد على Training Loss فقط.

7. The inference path must not depend on external APIs.
   يجب ألا يعتمد مسار Inference على External APIs.

8. Each experiment must preserve its model configuration and tokenizer artifacts.
   يجب الاحتفاظ بـ Model Configuration وTokenizer Artifacts لكل تجربة.

9. Random seeds must be recorded to support reproducibility.
   يجب تسجيل Random Seeds لدعم إعادة إنتاج النتائج.

10. Every module must pass its tests before integration.
    يجب أن تجتاز كل وحدة اختباراتِها قبل دمجها مع النظام.

---

## Conclusion | الخلاصة

### English

This design establishes a modular architecture for Mini Arabic GPT, with explicit responsibilities and interfaces across data processing, tokenization, model execution, training, evaluation, generation, and application layers.

The separation of these components supports maintainability, reproducibility, independent testing, and controlled experimentation. It also provides a clear foundation for implementing the system incrementally while preserving consistency between datasets, tokenizer versions, model configurations, and checkpoints.

### العربية

يحدد هذا التصميم بنية معيارية لنظام Mini Arabic GPT، مع توزيع واضح للمسؤوليات والواجهات بين معالجة البيانات، وTokenization، وتنفيذ النموذج، والتدريب، والتقييم، والتوليد، وطبقة التطبيق.

يسهم فصل هذه المكونات في تحسين قابلية الصيانة وإعادة إنتاج النتائج والاختبار المستقل وإدارة التجارب. كما يوفر أساساً واضحاً لتنفيذ النظام بصورة تدريجية، مع الحفاظ على التوافق بين مجموعات البيانات وإصدارات Tokenizer وإعدادات النموذج وCheckpoints.