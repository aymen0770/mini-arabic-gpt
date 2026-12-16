# My Mini Arabic GPT — System Design and Pipelines
# تصميم نظامي وخطوط المعالجة — Mini Arabic GPT

> A note to myself: this is the file I open when I need to know who owns what. If I'm about to put a piece of logic somewhere and I'm not sure it belongs there, I check here first.
>
> ملاحظة لنفسي: هذا هو الملف الذي أفتحه عندما أريد أن أعرف من المسؤول عن ماذا. إذا كنت على وشك وضع منطق معين في مكان ما ولست متأكداً أنه مكانه الصحيح، أرجع إلى هنا أولاً.

---

## 1. My Goal | الهدف

**English**

I want to pin down the internal design of my system: which file is responsible for what, how the modules talk to each other, how my data gets processed, and how training and evaluation work.

The core principle is separation of responsibilities:

- Data doesn't depend on the model.
- The tokenizer doesn't depend on the training engine.
- The model doesn't read files or save data.
- The training engine is the only one that updates weights.
- The evaluation engine never updates weights.
- The generation engine owns sampling and text generation.

**العربية**

أريد أن أحدد التصميم الداخلي لنظامي: أي ملف مسؤول عن ماذا، وكيف تتصل الوحدات ببعضها، وكيف تُعالج بياناتي، وكيف يعمل التدريب والتقييم.

المبدأ الأساسي هو فصل المسؤوليات:

- البيانات لا تعتمد على النموذج.
- الـ Tokenizer لا يعتمد على Training Engine.
- النموذج لا يتولى قراءة الملفات أو حفظ البيانات.
- Training Engine وحده مسؤول عن تحديث الأوزان.
- Evaluation Engine لا يحدّث الأوزان أبداً.
- Generation Engine مسؤول عن أخذ العينات وتوليد النصوص.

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

## 3. Who Is Responsible for What | مسؤوليات الوحدات

### 3.1 Tokenizer Module

**English:** It's responsible for:

- Arabic text normalization
- Vocabulary construction
- BPE training
- Encoding
- Decoding
- Saving and loading tokenizer artifacts

**العربية:** مسؤولة عن:

- Arabic text normalization
- Vocabulary construction
- BPE training
- Encoding
- Decoding
- Saving/loading tokenizer artifacts

The interface I'm planning / الواجهة التي أخطط لها:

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

**English:** This is a design interface, not the final implementation.

**العربية:** هذه واجهة تصميمية وليست التنفيذ النهائي.

### 3.2 Data Module

**English:** It's responsible for:

- Reading data
- Loading texts
- Converting them to token IDs
- Creating training windows
- Producing input/target pairs

**العربية:** مسؤولة عن:

- قراءة البيانات
- تحميل النصوص
- تحويلها إلى Token IDs
- إنشاء Training Windows
- إنتاج Input/Target pairs

### 3.3 Model Module

**English:** It's responsible for embeddings, attention, feed forward, transformer blocks, the final LayerNorm, and the LM head.

**العربية:** مسؤولة عن Embeddings وAttention وFeed Forward وTransformer Blocks وFinal LayerNorm وLM Head.

The interface / الواجهة:

```python
class MiniArabicGPT:

    def forward(self, input_ids, targets=None):
        pass

    def generate(self, input_ids, max_new_tokens):
        pass
```

**Note to myself:** I'd rather keep `generate` in the Generation Engine than stuff all generation responsibilities into the model. The interface above only shows the general capability.

**ملاحظة لنفسي:** أفضّل إبقاء `generate` في Generation Engine بدلاً من تحميل جميع مسؤوليات التوليد داخل النموذج. الواجهة أعلاه توضح فقط الإمكانية العامة.

### 3.4 Training Module

**English:** Managing training, managing the optimizer, computing loss, backpropagation, gradient clipping, checkpointing, and logging.

**العربية:** إدارة التدريب، وإدارة Optimizer، وحساب Loss، وBackpropagation، وGradient Clipping، وCheckpointing، وLogging.

### 3.5 Evaluation Module

**English:** Validation loss, perplexity, token-level metrics, generation analysis, and comparing experiments.

**العربية:** Validation Loss وPerplexity وToken-level Metrics وGeneration Analysis ومقارنة التجارب.

### 3.6 Application Module

**English:** Loading a checkpoint, receiving a prompt, controlling generation settings, and showing the output text.

**العربية:** تحميل Checkpoint، واستقبال Prompt، والتحكم في إعدادات التوليد، وعرض النص الناتج.

---

## 4. Contracts Between Modules | العقود بين الوحدات

**English:** I need clear contracts between modules so that no file depends on another file's internal details.

**العربية:** أحتاج إلى عقود واضحة بين الوحدات حتى لا يعتمد أي ملف على تفاصيل التنفيذ الداخلية لملف آخر.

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

### Interface Rules | قواعد الواجهات

1. All tensor IDs are `torch.long`. / جميع Tensor IDs من نوع `torch.long`.
2. All text is UTF-8. / جميع النصوص تستخدم UTF-8.
3. All configurations are saved in a reusable format. / جميع Configurations تُحفظ بصيغة قابلة لإعادة الاستخدام.
4. I never change the vocabulary after training starts. / لا أعدّل Vocabulary بعد بدء التدريب.
5. The model architecture never changes between checkpoints of the same experiment. / لا يتغير Model Architecture بين Checkpoints الخاصة بالتجربة نفسها.
6. Every checkpoint is tied to a specific tokenizer version. / كل Checkpoint يرتبط بنسخة Tokenizer محددة.
7. I always save the seed, hyperparameters, and data manifest. / أحفظ دائماً Seed وHyperparameters وData Manifest.

---

# 5. My Data Pipeline | خط معالجة البيانات

## 5.1 Data Sources | مصادر البيانات

**English:** I'm aiming for a varied set of Arabic texts from sources that are licensed, or open under clear terms.

**العربية:** أستهدف مجموعة نصوص عربية متنوعة من مصادر مرخصة أو مفتوحة بشروط واضحة.

| Type / النوع | Purpose / الغرض |
|---|---|
| Arabic books / كتب عربية | Building language patterns / بناء الأنماط اللغوية |
| Articles / مقالات | Sentence variety / تنوع الجمل |
| Educational content / محتوى تعليمي | Definitions and explanations / التعريفات والشروحات |
| Scientific texts / نصوص علمية | Terminology / المصطلحات |
| Licensed news / أخبار مرخصة | News-style patterns / الأنماط الإخبارية |
| General texts / نصوص عامة | Variety of expression / تنوع التعبير |

**English:** For every source I'll record:

**العربية:** لكل مصدر سأسجّل:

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

**Reminder to myself:** being able to access a text is not the same as having the right to redistribute it or use it commercially.

**تذكير لنفسي:** إمكانية الوصول إلى النص لا تعني الحق في إعادة توزيعه أو استخدامه تجارياً.

## 5.2 Arabic Text Normalization | تطبيع النص العربي

**English:** Arabic has spelling variations that affect tokenization. For example:

- أ، إ، آ
- ي، ى
- ة، ه
- Diacritics (التشكيل)
- Tatweel (التطويل)
- Punctuation
- Multiple spaces

**العربية:** اللغة العربية فيها اختلافات كتابية تؤثر في Tokenization. أمثلة:

- أ، إ، آ
- ي، ى
- ة، ه
- التشكيل
- التطويل
- علامات الترقيم
- المسافات المتعددة

### Normalization Policy | سياسة التطبيع

**English:** The policy has to be configurable. It shouldn't be a random pile of transformations. I'm splitting it into three groups:

**العربية:** يجب أن تكون سياسة التطبيع قابلة للتكوين، وليست سلسلة تحويلات عشوائية. أقسّمها إلى ثلاث مجموعات:

**A. Safe Normalization**

- Unicode normalization / تطبيع Unicode
- Removing tatweel / إزالة التطويل
- Unifying whitespace / توحيد المسافات
- Removing unnecessary invisible characters / إزالة المحارف غير المرئية غير الضرورية
- Handling empty lines / معالجة الأسطر الفارغة

**B. Optional Arabic Normalization**

- Unifying alef forms / توحيد أشكال الألف
- Handling alef maqsura / معالجة الألف المقصورة
- Removing diacritics or keeping them, depending on what my data experiments show / إزالة التشكيل أو الاحتفاظ به حسب تجربة البيانات

**C. Preservation Rules**

- Keep hamzas in the baseline version / الاحتفاظ بالهمزات في النسخة الأساسية
- Don't automatically turn ة into ه / عدم تحويل التاء المربوطة تلقائياً إلى هاء
- Don't delete punctuation without a reason / عدم حذف علامات الترقيم دون سبب
- Don't randomly delete numbers or Latin terms / عدم حذف الأرقام أو المصطلحات اللاتينية بصورة عشوائية

**Rule for myself:** always keep the raw copy. Never replace it with the cleaned one.

**قاعدة لنفسي:** أحتفظ دائماً بنسخة Raw ولا أستبدلها بالنسخة المنظفة.

## 5.3 Deduplication | إزالة التكرار

**English:** Duplicates cause overfitting and make my validation metrics misleading. My strategy:

1. Exact deduplication using a hash.
2. Remove documents that become identical after normalization.
3. Detect near-duplicates when needed.
4. Keep the source ID for every document.

I must run deduplication **before** the train/validation split.

**العربية:** التكرار يسبب Overfitting ويجعل Validation Metrics مضللة. استراتيجيتي:

1. Exact Deduplication باستخدام Hash.
2. إزالة الوثائق المتطابقة بعد التطبيع.
3. اكتشاف التكرار شبه المتطابق عند الحاجة.
4. الاحتفاظ بمعرّف المصدر لكل وثيقة.

يجب أن أنفّذ Deduplication **قبل** Train/Validation Split.

## 5.4 Dataset Splitting | تقسيم البيانات

| Split | Ratio / النسبة |
|---|---:|
| Train | 95% |
| Validation | 5% |
| Test | A separate set if possible / مجموعة منفصلة إن أمكن |

**English:** It's best to split at the document level, not at the sentence or window level. The reason is that I don't want pieces of the same document showing up in both training and testing. I keep the test split untouched and never use it to tune hyperparameters.

**العربية:** الأفضل أن أقسّم على مستوى الوثائق وليس على مستوى الجمل أو النوافذ. السبب أنني لا أريد أن تظهر أجزاء من الوثيقة نفسها في التدريب والاختبار. أحتفظ بـ Test Split ولا أستخدمه أبداً في ضبط Hyperparameters.

---

# 6. My Custom BPE Tokenizer | الـ BPE Tokenizer المخصص

## 6.1 Goal | الهدف

**English:** Build a project-specific subword tokenizer using Byte Pair Encoding. I won't rely on any pretrained weights or vocabulary.

**العربية:** بناء Subword Tokenizer خاص بمشروعي باستخدام Byte Pair Encoding. لن أعتمد على أي أوزان أو Vocabulary مدرّبة مسبقاً.

## 6.2 Special Tokens | الرموز الخاصة

| Token | Assigned ID / ID مخصص |
|---|---:|
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

**English:** I fix these IDs before training starts.

**العربية:** أثبّت هذه المعرّفات قبل بدء التدريب.

## 6.3 BPE Training Process | عملية تدريب BPE

**English:** It starts from characters:

**العربية:** تبدأ من المحارف:

```text
ا ل ل غ ة
ا ل ع ر ب ي ة
```

Then / ثم:

1. Build an initial character representation. / بناء تمثيل أولي للمحارف.
2. Count the frequency of adjacent pairs. / حساب تكرار الأزواج المتجاورة.
3. Pick the most frequent pair. / اختيار الزوج الأكثر تكراراً.
4. Merge that pair. / دمج الزوج.
5. Save the merge. / حفظ عملية الدمج.
6. Recount. / إعادة الحساب.
7. Stop when I reach the target vocabulary size. / التوقف عند الوصول إلى Vocabulary Size المستهدف.

Example / مثال:

```text
ا + ل = ال
ع + ر = عر
ع + ر + ب = عرب
```

**English:** These examples are just for illustration.

**العربية:** الأمثلة توضيحية فقط.

## 6.4 BPE Artifacts | ملفات الـ Tokenizer

**English:** My tokenizer file must contain:

**العربية:** يجب أن يحتوي ملف الـ Tokenizer عندي على:

- Vocabulary
- Merge Rules
- Special Token IDs
- Normalization Configuration
- Tokenizer Version
- Training Corpus Manifest
- Vocabulary Size

## 6.5 Encoding Contract | عقد الترميز

```text
Input:
"اللغة العربية جميلة"

Output:
[ID_1, ID_2, ID_3, ID_4]
```

## 6.6 Decoding Contract | عقد فك الترميز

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

## 6.7 Tokenizer Tests | اختبارات الـ Tokenizer

### Round-trip

```text
decode(encode(text)) == normalized_text
```

**English:** I need to test:

- Arabic letters
- Hamzas
- Diacritics
- Digits
- Punctuation
- Mixed Arabic and English text
- Empty text
- Unicode edge cases

**العربية:** يجب أن أختبر:

- الحروف العربية
- الهمزات
- التشكيل
- الأرقام
- علامات الترقيم
- النصوص المختلطة بالعربية والإنجليزية
- النصوص الفارغة
- Unicode Edge Cases

### Metrics

| Metric | Purpose / الغرض |
|---|---|
| Vocabulary Size | Dictionary size / حجم القاموس |
| Unknown Rate | Rate of unknown tokens / معدل الرموز غير المعروفة |
| Tokens per Character | Tokenization efficiency / كفاءة التجزئة |
| Compression Ratio | Text compression / ضغط النص |
| Round-trip Accuracy | Reconstruction integrity / سلامة الاسترجاع |

### An Important Engineering Note to Myself | ملاحظة هندسية مهمة لنفسي

**English:** I have to decide how to handle characters that aren't in my vocabulary. Relying on UNK alone can lose information on new text, so I should build the BPE on Unicode-aware character fallback or byte-level fallback, rather than depending on UNK for every unknown character.

**العربية:** يجب أن أحدد كيف أتعامل مع المحارف غير الموجودة في Vocabulary. الاعتماد على UNK وحده قد يؤدي إلى فقدان معلومات في نصوص جديدة، لذلك يجب أن أبني BPE على أساس Unicode-aware character fallback أو Byte-level fallback، بدلاً من الاعتماد على UNK لكل حرف غير معروف.

---

# 7. My Training Pipeline | خط معالجة التدريب

## 7.1 Next Token Prediction | توقع التوكن التالي

**English:** If my token sequence is:

**العربية:** إذا كانت سلسلة الرموز عندي:

```text
[A, B, C, D, E, F]
```

I create / أنشئ:

```text
Input:
[A, B, C, D, E]

Target:
[B, C, D, E, F]
```

**English:** Every position learns to predict the token that follows it.

**العربية:** كل موضع يتعلم توقع الرمز التالي له.

## 7.2 Sliding Windows | النوافذ المنزلقة

**English:** My setup:

**العربية:** إعدادي:

```text
Context Length = 256
Stride = 256
```

I can use a smaller stride during experiments to get more window overlap, but that makes the training set bigger and adds repetition.

أستطيع استخدام Stride أصغر في مرحلة التجارب لزيادة تداخل النوافذ، لكن ذلك يزيد حجم التدريب والتكرار.

### Dataset Construction | بناء الـ Dataset

**English:** I turn documents into logically independent token streams. I must never create a window that crosses from the end of one document into the start of another without an EOS or an explicit separation. I prefer EOS between documents, while making sure no data leaks between splits.

**العربية:** أحوّل الوثائق إلى Token Streams مستقلة منطقياً. يجب ألا أنشئ نافذة تنتقل من نهاية وثيقة إلى بداية وثيقة أخرى دون EOS أو فصل صريح. أفضّل استخدام EOS للفصل بين الوثائق، مع التأكد من عدم تسرب بيانات بين Splits.

## 7.3 Batch Construction | بناء الـ Batches

```text
Input  = [B, 256]
Target = [B, 256]
```

**English:** I start experiments with a small micro batch size, like 4 or 8, then raise it after measuring VRAM.

**العربية:** أبدأ التجارب بـ Micro Batch Size صغير، مثلاً 4 أو 8، ثم أرفع القيمة بعد قياس VRAM.

## 7.4 Loss Function | دالة الخسارة

Cross Entropy:

```text
Loss = CE(Logits, Targets)
```

Shapes / الأبعاد:

```text
Logits:
[B, 256, 8192]

Targets:
[B, 256]
```

**English:** Before computing the loss, I reshape the logits to:

**العربية:** قبل حساب Loss، أحوّل Logits إلى:

```text
[B × 256, 8192]
```

And the targets to / والأهداف إلى:

```text
[B × 256]
```

**Rule for myself:** compute the loss in FP32 or another suitably stable precision, even when the forward pass uses mixed precision.

**قاعدة لنفسي:** يجب أن يكون حساب Loss في FP32 أو بدقة مستقرة مناسبة، حتى عند استخدام Mixed Precision في Forward Pass.

## 7.5 Optimizer

AdamW:

```text
Learning Rate = 3e-4
Betas = (0.9, 0.95)
Weight Decay = 0.1
```

**English:** I don't apply weight decay to biases or LayerNorm parameters.

**العربية:** لا أطبّق Weight Decay على Bias وLayerNorm Parameters.

## 7.6 Learning Rate Schedule | جدول معدل التعلم

**English:** Warmup, then cosine decay.

**العربية:** Warmup ثم Cosine Decay.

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

My setup / إعدادي:

- Warmup: 5% of total training steps. / 5% من إجمالي Training Steps.
- Cosine decay after warmup. / Cosine Decay بعد Warmup.
- Minimum LR: a small fraction of the peak LR. / Minimum LR: نسبة صغيرة من Peak LR.

## 7.7 Mixed Precision

**English:** I pick the precision based on what my GPU supports.

**العربية:** أختار Precision بناءً على دعم GPU عندي.

| Precision | Use / الاستخدام |
|---|---|
| FP32 | Stable baseline / Baseline مستقر |
| FP16 | Supported GPUs / GPUs المدعومة |
| BF16 | When the hardware supports it / عند دعم Hardware المناسب |
| TF32 | Speeds up some FP32 ops on supported NVIDIA GPUs / تسريع بعض عمليات FP32 على NVIDIA المدعومة |

**English:** With FP16, I use GradScaler when needed.

**العربية:** في حالة FP16، أستخدم GradScaler عند الحاجة.

## 7.8 Gradient Accumulation

**English:** When my VRAM can't handle a big batch:

**العربية:** عندما لا تسمح VRAM باستخدام Batch كبير:

```text
Effective Batch Size =
Micro Batch Size × Accumulation Steps
```

Example / مثال:

```text
Micro Batch = 4
Accumulation = 8

Effective Batch = 32
```

**Reminders to myself:**

- Divide the loss by the number of accumulation steps before calling backward.
- Run the optimizer step after all accumulation steps finish, not after every micro batch.

**تذكيرات لنفسي:**

- أقسم Loss على عدد خطوات Accumulation قبل Backward.
- أنفّذ Optimizer Step بعد اكتمال خطوات التجميع، وليس بعد كل Micro Batch.

## 7.9 Gradient Clipping

```text
Max Grad Norm = 1.0
```

**English:** I apply it after backward and before the optimizer step. With mixed precision, I must unscale before clipping.

**العربية:** أطبّقه بعد Backward وقبل Optimizer Step. مع Mixed Precision، يجب أن أنفّذ Unscale قبل Gradient Clipping.

## 7.10 Checkpointing

**English:** I must save:

**العربية:** يجب أن أحفظ:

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

**English:** Two kinds of checkpoints:

- `latest.pt`: the most recent training state.
- `best.pt`: the best validation loss.

Saving should be safe: write to a temporary file, then replace atomically whenever possible.

**العربية:** نوعان من Checkpoints:

- `latest.pt`: آخر حالة تدريب.
- `best.pt`: أفضل Validation Loss.

يجب أن يتم الحفظ بصورة آمنة: أكتب إلى ملف مؤقت ثم أستبدل الملف بصورة ذرية (Atomic Replace) متى أمكن.

---

# 8. Monitoring and Evaluation | المراقبة والتقييم

## 8.1 Training Metrics | مقاييس التدريب

| Metric | Description / الوصف |
|---|---|
| Training Loss | Training loss / خسارة التدريب |
| Validation Loss | Validation loss / خسارة التحقق |
| Perplexity | Prediction quality / جودة التوقع |
| Learning Rate | Learning rate / معدل التعلم |
| Gradient Norm | Gradient size / حجم التدرجات |
| Tokens/sec | Training speed / سرعة التدريب |
| Peak VRAM | Peak memory use / أعلى استهلاك |
| Step Time | Time per step / زمن الخطوة |

## 8.2 Perplexity

**English:** It's computed from the mean token-level cross entropy:

**العربية:** تُحسب من متوسط Cross Entropy على مستوى التوكنات:

```text
Perplexity = exp(Mean Cross Entropy)
```

**English:** I must compute it with the same tokenizer and the same text processing.

**العربية:** يجب أن أحسبها باستخدام نفس Tokenizer ونفس طريقة معالجة النصوص.

## 8.3 Evaluation Protocol | بروتوكول التقييم

1. Evaluate on validation periodically. / أقيّم Validation بشكل دوري.
2. Keep the best checkpoint. / أحتفظ بأفضل Checkpoint.
3. Choose hyperparameters using validation. / أختار Hyperparameters باستخدام Validation.
4. Run one single final evaluation on test. / أجري تقييماً نهائياً واحداً على Test.
5. Record the experiment settings and results. / أسجّل إعدادات التجربة والنتائج.

**English:** A falling training loss alone is not proof that my model is good.

**العربية:** انخفاض Training Loss وحده ليس دليلاً على جودة النموذج.

## 8.4 Generation Evaluation | تقييم التوليد

**English:** My generation tests cover:

- Sentence completion
- Generating short paragraphs
- Handling text with punctuation
- Linguistic coherence
- Unwanted repetition
- Producing invalid tokens
- Respecting the context length limit

I can also add human evaluation on a sample of outputs.

**العربية:** اختبارات التوليد عندي تشمل:

- تكملة الجمل
- توليد فقرات قصيرة
- التعامل مع نصوص ذات علامات ترقيم
- الاستمرارية اللغوية
- التكرار غير المرغوب
- إنتاج الرموز غير الصالحة
- الالتزام بحدود Context Length

ويمكنني إضافة تقييم بشري لعينة من المخرجات.

## 8.5 Success Metrics | معايير النجاح

**English:** I won't fix a perplexity target in advance, because a fair comparison needs an identical corpus and tokenizer. I'll use operational success criteria instead:

**العربية:** لن أفرض قيمة Perplexity ثابتة مسبقاً، لأن المقارنة العادلة تتطلب Corpus وTokenizer متطابقين. سأستخدم معايير نجاح تشغيلية بدلاً من ذلك:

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

# 9. Managing My Experiments | إدارة التجارب

**English:** I log every experiment. For example:

**العربية:** أسجّل كل تجربة. مثال:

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

**English:** I'll prefer CSV or JSON for recording results, and TensorBoard for viewing the curves.

**العربية:** أفضّل CSV أو JSON لتسجيل النتائج، وTensorBoard لعرض المنحنيات.

---

# 10. My Operating Rules | مبادئ التشغيل

**English:** Ten rules I won't break:

1. I don't change the tokenizer after training starts.
2. I don't change the model configuration when resuming from a checkpoint.
3. I don't touch the test set during development.
4. I don't mix data sources without recording them.
5. I don't store training data inside a checkpoint.
6. I don't rely on training loss alone.
7. I don't use any external API in the inference path.
8. I keep a copy of the config and tokenizer for every experiment.
9. I use seeds so I can reproduce results.
10. I test every module before merging it into the system.

**العربية:** عشر قواعد لن أكسرها:

1. لا أغيّر Tokenizer بعد بدء التدريب.
2. لا أغيّر Model Configuration عند استئناف Checkpoint.
3. لا أستخدم Test Set أثناء التطوير.
4. لا أخلط مصادر البيانات دون تسجيلها.
5. لا أحفظ بيانات التدريب داخل Checkpoint.
6. لا أعتمد على Training Loss فقط.
7. لا أستخدم API خارجي في مسار Inference.
8. أحتفظ بنسخ من Config وTokenizer لكل تجربة.
9. أستخدم Seeds لتسهيل إعادة الإنتاج.
10. أختبر كل Module قبل دمجه مع النظام.
