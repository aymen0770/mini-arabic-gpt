# My Mini Arabic GPT — Architecture Decision Records (ADRs)
# قراراتي المعمارية في Mini Arabic GPT

> A note to myself: when I'm tempted to change something big halfway through, I read the decision here first. I made these choices for reasons. If I want to overturn one, I need a better reason and a measurement, not just a mood.
>
> ملاحظة لنفسي: عندما أُغرى بتغيير شيء كبير في منتصف الطريق، أقرأ القرار هنا أولاً. اتخذت هذه الخيارات لأسباب. وإذا أردت نقض أحدها فأحتاج إلى سبب أفضل وإلى قياس، لا إلى مزاج عابر.

---

## 1. Why This Document Exists | الهدف

**English**

I'm writing down the main architectural decisions that shape Mini Arabic GPT, the alternatives I considered, and the technical reasons behind each choice. I'm using the Architecture Decision Records (ADR) style.

Every decision has:

- **Context:** the problem or need.
- **Decision:** what I decided.
- **Alternatives:** the other options.
- **Rationale:** why I chose this one.
- **Consequences:** what it costs me and what it gives me.
- **Validation:** how I'll check that the decision was right.

**العربية**

أوثّق هنا القرارات المعمارية الأساسية التي تحدد تصميم Mini Arabic GPT، والبدائل التي درستها، والأسباب التقنية وراء كل اختيار. أستخدم أسلوب Architecture Decision Records (ADR).

كل قرار يحتوي على:

- **Context:** المشكلة أو الحاجة.
- **Decision:** القرار الذي اتخذته.
- **Alternatives:** البدائل.
- **Rationale:** سبب اختياري.
- **Consequences:** النتائج والمفاضلات.
- **Validation:** كيف سأتحقق من صحة القرار.

---

# ADR-001: Build the BPE Tokenizer from Scratch
# بناء BPE Tokenizer من الصفر

## Status

Accepted.

## Context | السياق

**English:** My model has to turn Arabic text into token IDs. Ready-made libraries like SentencePiece and Hugging Face Tokenizers exist, but they hide part of the details I want to learn and implement myself. The point of this project is to understand how a tokenizer is built and trained, not just to use one.

**العربية:** نموذجي يحتاج إلى تحويل النصوص العربية إلى Token IDs. توجد مكتبات جاهزة مثل SentencePiece وHugging Face Tokenizers، لكنها تخفي جزءاً من التفاصيل التي أريد أن أتعلمها وأنفّذها بنفسي. هدف المشروع أن أفهم كيف يُبنى الـ Tokenizer ويُدرَّب، لا أن أستخدمه فقط.

## Decision | القرار

**English:** I'll implement a custom BPE tokenizer in Python. Its components:

1. Unicode-aware text normalization
2. Initial vocabulary construction
3. Pair frequency counting
4. Pair merging
5. Vocabulary management
6. Encoding
7. Decoding
8. Artifact serialization

**العربية:** سأنفّذ BPE Tokenizer مخصصاً باستخدام Python. مكوّناته:

1. Unicode-aware Text Normalization
2. Initial Vocabulary Construction
3. Pair Frequency Counting
4. Pair Merging
5. Vocabulary Management
6. Encoding
7. Decoding
8. Artifact Serialization

Target vocabulary size / حجم المفردات المستهدف:

```text
Vocabulary Size = 8192
```

Special tokens / الرموز الخاصة:

```text
PAD = 0
UNK = 1
BOS = 2
EOS = 3
```

## Alternatives | البدائل

### Alternative A: SentencePiece

**Pros / المميزات:**

- Mature implementation / تنفيذ ناضج
- Good performance / أداء جيد
- Subword tokenization support / دعم Subword Tokenization
- Easy to use / سهولة الاستخدام

**Cons / العيوب:**

- It doesn't meet my goal of writing BPE and understanding its internals. / لا يحقق هدف كتابة خوارزمية BPE وفهم تفاصيلها داخلياً.
- Part of the training is hidden behind the library. / جزء من عمليات التدريب مخفي خلف المكتبة.

### Alternative B: Hugging Face Tokenizers

**Pros / المميزات:**

- High performance / أداء مرتفع
- Supports multiple algorithms / دعم خوارزميات متعددة
- Easy to save and load the vocabulary / سهولة حفظ واسترجاع Vocabulary

**Cons / العيوب:**

- It reduces the educational side of implementing the internals. / يقلل الجانب التعليمي المتعلق بالتنفيذ الداخلي.
- It makes my project depend on an external tokenizer implementation. / يجعل المشروع معتمداً على تنفيذ خارجي للـ Tokenizer.

### Alternative C: Character-Level Tokenization

**Pros / المميزات:**

- Simple / بسيط
- No BPE needed / لا يحتاج إلى BPE
- Works directly with letters / يتعامل مباشرة مع الحروف

**Cons / العيوب:**

- Longer sequences / تسلسلات أطول
- Higher attention cost / تكلفة Attention أعلى
- More steps needed to learn words and structures / يحتاج إلى خطوات أكثر لتعلم الكلمات والتراكيب

## Rationale | المبررات

**English:** BPE gives me a balance between:

- Sequence length
- Vocabulary efficiency
- Handling new words
- Representing recurring morphological units

And implementing it myself serves the educational and research goal of the project.

**العربية:** BPE يحقق لي توازناً بين:

- حجم التسلسل
- كفاءة Vocabulary
- التعامل مع الكلمات الجديدة
- تمثيل الوحدات الصرفية المتكررة

كما أن تنفيذه بنفسي يحقق الهدف التعليمي والبحثي للمشروع.

## Consequences | النتائج

**Upsides / الإيجابيات:**

- I own a vocabulary built for my project. / أمتلك Vocabulary خاصاً بمشروعي.
- Full control over normalization. / تحكم كامل في Normalization.
- I understand how tokens get built. / أفهم آلية بناء الرموز.
- I can develop an Arabic-specific algorithm later. / أستطيع تطوير خوارزمية خاصة باللغة العربية لاحقاً.

**Downsides / السلبيات:**

- Extra development and testing time. / وقت تطوير واختبار إضافي.
- A chance of bugs in the merge rules. / احتمال وجود أخطاء في Merge Rules.
- Slower than optimized libraries. / أداء أبطأ من المكتبات المحسّنة.
- I have to handle Unicode carefully. / يجب أن أعالج Unicode بعناية.

## Validation | التحقق

**English:** It has to pass:

- Round-trip tests
- Vocabulary consistency
- Unknown token tests
- Arabic Unicode tests
- Compression ratio evaluation
- Encoding/decoding benchmark

**العربية:** يجب أن يجتاز:

- Round-trip Tests
- Vocabulary Consistency
- Unknown Token Tests
- Arabic Unicode Tests
- Compression Ratio Evaluation
- Encoding/Decoding Benchmark

---

# ADR-002: Write the Transformer with torch.nn.Module
# كتابة Transformer باستخدام torch.nn.Module

## Status

Accepted.

## Context | السياق

**English:** I need to build a decoder-only Transformer from scratch. Ready-made libraries offer GPT and Transformer models, but using them would hide the details of:

- Attention computation
- Causal masking
- Residual connections
- Layer normalization
- Feed-forward networks
- Logits generation

**العربية:** أحتاج إلى بناء Decoder-only Transformer من الصفر. توجد مكتبات جاهزة توفر نماذج GPT وTransformer، لكن استخدامها سيخفي تفاصيل:

- Attention Computation
- Causal Masking
- Residual Connections
- Layer Normalization
- Feed Forward Networks
- Logits Generation

## Decision | القرار

**English:** I'll write every layer of the model using:

```text
torch.nn.Module
```

**العربية:** سأكتب كل طبقات النموذج باستخدام:

```text
torch.nn.Module
```

Components / المكونات:

```text
TokenEmbedding
PositionEmbedding
CausalSelfAttention
MultiHeadAttention
FeedForward
TransformerBlock
FinalLayerNorm
LanguageModelHead
MiniArabicGPT
```

**English:** I'll use PyTorch autograd and the basic tensor operations. I won't use ready-made model libraries to build the architecture or load weights.

**العربية:** سأستخدم PyTorch Autograd وعمليات Tensor الأساسية. لن أستخدم مكتبات النماذج الجاهزة لبناء المعمارية أو تحميل الأوزان.

## Alternatives | البدائل

### Alternative A: Hugging Face Transformers

**Pros / المميزات:**

- Mature library / مكتبة ناضجة
- Ready-made models / نماذج جاهزة
- Training and evaluation tools / أدوات تدريب وتقييم
- Easy checkpoint handling / سهولة استخدام Checkpoints

**Cons / العيوب:**

- Hides implementation details / يخفي تفاصيل التنفيذ
- Doesn't fully meet my learning goal / لا يحقق الهدف التعليمي بالكامل
- Makes my own GPT architecture less clear / يجعل بناء معمارية GPT الخاصة بي أقل وضوحاً

### Alternative B: Writing the Math in NumPy | كتابة العمليات الرياضية بـ NumPy

**Pros / المميزات:**

- Low-level understanding / فهم منخفض المستوى
- Control over the computations / التحكم في الحسابات

**Cons / العيوب:**

- Hard to use the GPU directly / عدم الاستفادة المباشرة من GPU بسهولة
- No built-in autograd / غياب Autograd المدمج
- Hard to build an efficient training engine / صعوبة بناء Training Engine فعال

### Alternative C: PyTorch Functional API

**English:** Using operations like:

```text
torch.matmul
torch.softmax
torch.nn.functional
```

**Pros / المميزات:**

- Direct control over computations / تحكم مباشر في الحسابات
- Great flexibility / مرونة كبيرة
- Good for building attention / مناسب لبناء Attention

**Cons / العيوب:**

- Needs good organization / يحتاج إلى تنظيم جيد
- Code can get unclear if I don't split it into modules / قد يجعل الكود أقل وضوحاً إذا لم أقسّم الوحدات

## Rationale | المبررات

**English:** Using `torch.nn.Module` with the basic operations gives me a good balance of:

- Architectural clarity
- Ease of testing
- Parameter management
- Backpropagation
- CUDA support

**العربية:** استخدام `torch.nn.Module` مع العمليات الأساسية يحقق توازناً جيداً بين:

- الوضوح المعماري
- سهولة الاختبار
- إدارة Parameters
- Backpropagation
- دعم CUDA

## Consequences | النتائج

**Upsides / الإيجابيات:**

- Full understanding of the model architecture. / فهم كامل لمعمارية النموذج.
- I can modify every layer. / أستطيع تعديل كل طبقة.
- Easy shape testing. / سهولة اختبار الأبعاد.
- Easy parameter counting. / سهولة حساب Parameter Count.

**Downsides / السلبيات:**

- I'm responsible for writing the masking correctly. / أنا المسؤول عن كتابة Masking بصورة صحيحة.
- A chance of tensor shape bugs. / احتمال وجود أخطاء في Tensor Shapes.
- I need gradient and numerical stability tests. / الحاجة إلى اختبارات Gradient وNumerical Stability.
- Longer development time. / وقت تطوير أطول.

## Validation | التحقق

1. Forward pass
2. Backward pass
3. Causal mask tests
4. Gradient tests
5. Parameter count
6. Save/load equivalence
7. Compare my attention against a simple reference implementation on small inputs / مقارنة Attention مع تنفيذ مرجعي بسيط على مدخلات صغيرة

---

# ADR-003: A Model Size of 8–15M Parameters
# اختيار حجم النموذج 8–15M Parameters

## Status

Accepted.

## Context | السياق

**English:** My project targets a local machine with:

- RAM: 16 GB
- NVIDIA GPU: at least 8 GB VRAM, according to the advertised specs
- Python
- Intermediate programming level

I need a model I can train locally without depending on a cloud GPU.

**العربية:** مشروعي يستهدف جهازاً محلياً يحتوي على:

- RAM: 16 GB
- NVIDIA GPU: VRAM لا تقل عن 8 GB حسب المواصفات المعلنة
- Python
- مستوى برمجي متوسط

أحتاج إلى نموذج أستطيع تدريبه محلياً دون الاعتماد على Cloud GPU.

## Decision | القرار

| Parameter | Value |
|---|---:|
| Vocabulary | 8192 |
| Layers | 4 |
| Embedding Dimension | 320 |
| Heads | 4 |
| Head Dimension | 80 |
| FFN Dimension | 1280 |
| Context Length | 256 |
| Dropout | 0.1 |
| Parameters | About 10.25M / حوالي 10.25M |

**English:** I'm using an untied LM head so the parameter count stays within my target range.

**العربية:** سأستخدم Untied LM Head لتبقى المعاملات ضمن المجال المستهدف.

## Alternatives | البدائل

### Alternative A: A Smaller Model | نموذج أصغر

```text
Layers = 2
Embedding = 128
Heads = 4
Context = 128
```

**Pros / المميزات:**

- Faster training / تدريب أسرع
- Lower memory use / استهلاك أقل للذاكرة
- Good for early tests / مناسب للاختبارات الأولية

**Cons / العيوب:**

- Lower representational capacity / قدرة تمثيلية أقل
- Limited capacity to learn linguistic relationships / سعة محدودة لتعلم العلاقات اللغوية
- Less suitable for a full GPT architecture experiment / أقل ملاءمة لتجربة معمارية GPT متكاملة

### Alternative B: A Medium Model | نموذج متوسط

```text
Layers = 4
Embedding = 320
Heads = 4
Context = 256
```

**Pros / المميزات:**

- A balance between model size and complexity / توازن بين حجم النموذج والتعقيد
- Good for studying attention / مناسب لدراسة Attention
- Trainable locally with batch size tuning / قابل للتدريب المحلي مع ضبط Batch Size

**Cons / العيوب:**

- Needs enough data / يحتاج إلى بيانات كافية
- Training may take a long time / التدريب قد يستغرق وقتاً طويلاً
- Needs careful memory management / يحتاج إلى إدارة دقيقة للذاكرة

### Alternative C: A Larger Model | نموذج أكبر

```text
Layers = 12
Embedding = 768
Heads = 12
Context = 1024
```

**Pros / المميزات:**

- Greater representational capacity / قدرة تمثيلية أكبر
- More room to learn linguistic relationships / مساحة أوسع لتعلم العلاقات اللغوية

**Cons / العيوب:**

- High memory use / استهلاك ذاكرة مرتفع
- Expensive training / تدريب مكلف
- Needs far more data / يتطلب بيانات أكثر بكثير
- Doesn't fit my project's time and compute budget / غير مناسب لميزانية المشروع الزمنية والحاسوبية

## Rationale | المبررات

**English:** The medium setup serves my project goals:

- Build a real Transformer.
- Experiment with multi-head attention.
- Study causal language modeling.
- Train the model locally.
- Finish the system in 30 days.

**العربية:** الإعداد المتوسط يحقق أهداف مشروعي:

- بناء Transformer حقيقي.
- تجربة Multi-Head Attention.
- دراسة Causal Language Modeling.
- تدريب النموذج محلياً.
- إكمال النظام خلال 30 يوماً.

## Consequences | النتائج

**Upsides / الإيجابيات:**

- A size that suits local experiments. / حجم مناسب للتجارب المحلية.
- Easy to inspect the architecture. / سهولة فحص المعمارية.
- I can adjust hyperparameters. / إمكانية تعديل Hyperparameters.

**Downsides / السلبيات:**

- The model won't learn language knowledge at the level of large models. / لن يتعلم النموذج المعرفة اللغوية بمستوى النماذج الكبيرة.
- Generation quality is limited by my data and training. / جودة التوليد محدودة بحجم البيانات والتدريب.
- I have to watch VRAM. / أحتاج إلى مراقبة VRAM.

## Validation | التحقق

**English:** Before full training:

1. Count the parameters.
2. Measure VRAM during the forward pass.
3. Measure VRAM during the backward pass.
4. Run a short training experiment.
5. Measure tokens/sec.
6. Pick a suitable batch size.

**Reminder to myself:** I don't estimate VRAM from parameter count alone. I have to measure activations, gradients, and optimizer states too.

**العربية:** قبل التدريب الكامل:

1. أحسب Parameters.
2. أقيس VRAM أثناء Forward.
3. أقيس VRAM أثناء Backward.
4. أنفّذ تجربة تدريب قصيرة.
5. أقيس Tokens/sec.
6. أحدد Batch Size مناسباً.

**تذكير لنفسي:** لا أعتمد على حجم Parameters وحده لتقدير VRAM؛ يجب أن أقيس Activations وGradients وOptimizer States أيضاً.

---

# ADR-004: Training from Scratch vs. Fine-tuning
# التدريب من الصفر مقابل Fine-tuning

## Status

Accepted.

## Context | السياق

**English:** There are two ways to build an Arabic model:

1. Take a ready-made Arabic model and retrain it.
2. Create a new architecture and train it with random weights.

My stated goal is to build the model from scratch.

**العربية:** يمكن بناء نموذج عربي بطريقتين:

1. استخدام نموذج عربي جاهز وإعادة تدريبه.
2. إنشاء معمارية جديدة وتدريبها بأوزان عشوائية.

هدفي المعلن هو بناء نموذج من الصفر.

## Decision | القرار

**English:** I'll use random initialization. All the weights of:

- Token embeddings
- Position embeddings
- Attention projections
- Feed-forward layers
- LM head

start from a random initialization suited to the architecture.

I will not use:

- AraBERT weights
- MARBERT weights
- Pretrained GPT weights
- Any ready-made model checkpoint

**العربية:** سأستخدم Random Initialization. جميع أوزان:

- Token Embeddings
- Position Embeddings
- Attention Projections
- Feed Forward Layers
- LM Head

تبدأ بتهيئة عشوائية مناسبة للمعمارية.

لن أستخدم:

- AraBERT Weights
- MARBERT Weights
- GPT Pretrained Weights
- أي Model Checkpoint جاهز

## Alternatives | البدائل

### Alternative A: Fine-tuning AraBERT

**Pros / المميزات:**

- Prior Arabic understanding / فهم عربي مسبق
- Good classification results / نتائج جيدة في التصنيف
- Usually needs less training data / يحتاج بيانات تدريب أقل عادةً

**Cons / العيوب:**

- AraBERT is an encoder model. / AraBERT نموذج Encoder.
- It isn't a traditional GPT-style generator. / ليس نموذج توليد GPT تقليدياً.
- It breaks my train-from-scratch requirement. / لا يحقق شرط التدريب من الصفر.

### Alternative B: Fine-tuning MARBERT

**Pros / المميزات:**

- Suited to Arabic text and dialects / مناسب للنصوص واللهجات العربية
- Good representation of social-media Arabic / تمثيل جيد للغة العربية الاجتماعية

**Cons / العيوب:**

- Depends on pretrained weights / يعتمد على أوزان مسبقة
- Doesn't achieve my goal of an independent language model / لا يحقق هدف بناء نموذج لغوي مستقل
- Comes with the limits of the original model / يتطلب التعامل مع قيود النموذج الأصلي

### Alternative C: Using a Ready-Made GPT | استخدام GPT جاهز

**Pros / المميزات:**

- Usually better generation quality / جودة توليد أفضل عادةً
- Faster development / تطوير أسرع
- Stronger practical results / نتائج عملية أقوى

**Cons / العيوب:**

- Doesn't meet my core research goal / لا يحقق الهدف البحثي الأساسي
- Hides the fundamentals of training / يخفي تفاصيل التدريب الأساسي
- Doesn't let me study learning from random initialization / لا يسمح بدراسة التعلم من التهيئة العشوائية

## Rationale | المبررات

**English:** Training from scratch lets me study:

- How a Transformer learns language
- How embeddings evolve
- How attention learns relationships between tokens
- How loss changes during training
- The effect of data size on generation
- The effect of vocabulary size on learning

**العربية:** التدريب من الصفر يسمح لي بدراسة:

- كيف يتعلم Transformer اللغة
- كيف تتطور Embeddings
- كيف تتعلم Attention العلاقات بين الرموز
- كيف يتغير Loss مع التدريب
- تأثير حجم البيانات على التوليد
- تأثير Vocabulary Size على التعلم

## Consequences | النتائج

**Upsides / الإيجابيات:**

- An independent model. / نموذج مستقل.
- Deep understanding of training. / فهم عميق للتدريب.
- I can study every stage of learning. / إمكانية دراسة جميع مراحل التعلم.
- I own checkpoints that are really mine. / امتلاك Checkpoints خاصة بمشروعي.

**Downsides / السلبيات:**

- Needs more data. / يحتاج إلى بيانات أكثر.
- Needs longer training time. / يحتاج إلى وقت تدريب أطول.
- Quality will be lower than pretrained models. / جودة النموذج ستكون أقل من النماذج المدرَّبة مسبقاً.
- Getting coherent Arabic generation takes many experiments. / الوصول إلى توليد عربي متماسك يتطلب تجارب كثيرة.

## Validation | التحقق

**English:** I must prove that:

1. All parameters started from random initialization.
2. No pretrained weights are present.
3. Training uses my project's data.
4. Checkpoints come from my own training pipeline.
5. Validation loss improves compared to the start of training.
6. The model can complete text that wasn't in the training split.

**العربية:** يجب أن أثبت أن:

1. جميع Parameters بدأت بتهيئة عشوائية.
2. لا توجد Pretrained Weights.
3. التدريب يستخدم بيانات مشروعي.
4. Checkpoints ناتجة عن Training Pipeline الخاص بي.
5. Validation Loss يتحسن مقارنة ببداية التدريب.
6. النموذج يستطيع إكمال نصوص لم تظهر في Training Split.

---

# ADR-005: Choosing Pre-LayerNorm
# اختيار Pre-LayerNorm

## Status

Accepted.

## Context | السياق

**English:** LayerNorm can go before or after attention and feed-forward.

**العربية:** يمكن وضع LayerNorm قبل أو بعد Attention وFeed Forward.

## Decision | القرار

**English:** I'm adopting Pre-LayerNorm:

**العربية:** أعتمد Pre-LayerNorm:

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

## Alternatives | البدائل

- Post-LayerNorm
- Pre-LayerNorm
- RMSNorm

## Rationale | المبررات

**English:** Pre-LN suits a small decoder-only model trained from random initialization. It helps keep gradient flow stable in many training setups.

**العربية:** Pre-LN اختيار مناسب لنموذج Decoder-only صغير يُدرَّب من تهيئة عشوائية. ويساعد على استقرار Gradient Flow في كثير من إعدادات التدريب.

## Consequences | النتائج

- A LayerNorm before every sub-layer. / إضافة LayerNorm قبل كل Sub-layer.
- I must use a final LayerNorm. / ضرورة استخدام Final LayerNorm.
- A slight increase in parameter count. / زيادة طفيفة في عدد Parameters.

---

# ADR-006: Learned Positional Embeddings
# Learned Positional Embeddings

## Status

Accepted.

## Context | السياق

**English:** The model needs to know the order of tokens.

**العربية:** النموذج يحتاج إلى معرفة ترتيب Tokens.

## Decision | القرار

**English:** I'll use learned absolute positional embeddings of size:

**العربية:** سأستخدم Learned Absolute Positional Embeddings بحجم:

```text
[256, 320]
```

## Alternatives | البدائل

### Sinusoidal Positional Embeddings

- No parameters to learn. / لا تحتاج إلى تعلم Parameters.
- Provide a fixed positional representation. / توفر تمثيلاً موضعياً ثابتاً.
- But they aren't necessary for this project. / لكنها ليست ضرورية في هذا المشروع.

### RoPE

- Suits many modern decoder-only models. / مناسب للعديد من نماذج Decoder-only الحديثة.
- Has good properties for handling positions. / يدعم خصائص جيدة للتعامل مع المواقع.
- Needs extra implementation and testing. / يحتاج إلى تنفيذ واختبارات إضافية.

## Rationale | المبررات

**English:** Learned positional embeddings are simpler to implement and understand, and they fit a fixed context length.

**العربية:** Learned Positional Embeddings أبسط في التنفيذ والفهم، وتناسب Context Length الثابت.

## Consequences | النتائج

- I can't go past 256 tokens without changing the architecture. / لا أستطيع تجاوز 256 Token دون تعديل المعمارية.
- The position embeddings have to be learned during training. / تحتاج Position Embeddings إلى ضبط أثناء التدريب.
- Changing the context length means handling checkpoints carefully. / تغيير Context Length يتطلب التعامل مع Checkpoints بعناية.

---

# ADR-007: AdamW and a Cosine Learning Rate Schedule
# AdamW وCosine Learning Rate Schedule

## Status

Accepted.

## Context | السياق

**English:** I need a stable optimizer and a suitable learning rate schedule.

**العربية:** أحتاج إلى Optimizer مستقر وجدولة Learning Rate مناسبة.

## Decision | القرار

```text
Optimizer: AdamW
Learning Rate: 3e-4
Betas: (0.9, 0.95)
Weight Decay: 0.1
Gradient Clipping: 1.0
Warmup: 5%
Scheduler: Cosine Decay
```

**English:** These are starting values, not guaranteed final ones.

**العربية:** هذه قيم ابتدائية وليست قيماً نهائية مضمونة.

## Alternatives | البدائل

- SGD
- Adam
- RMSProp
- Constant Learning Rate
- Linear Decay

## Rationale | المبررات

**English:** AdamW is a good starting point for training a small Transformer, and it separates weight decay from Adam's updates. Warmup reduces the risk of large updates early in training, while cosine decay lowers the learning rate gradually.

**العربية:** AdamW مناسب كبداية لتدريب Transformer صغير، ويتيح فصل Weight Decay عن تحديثات Adam. Warmup يقلل مخاطر التحديثات الكبيرة في بداية التدريب، بينما Cosine Decay يسمح بخفض Learning Rate تدريجياً.

## Consequences | النتائج

- I must log the learning rate at every stage. / يجب أن أسجّل Learning Rate في كل مرحلة.
- I must save the scheduler state inside the checkpoint. / يجب أن أحفظ Scheduler State داخل Checkpoint.
- I must fix the total training steps before the schedule starts. / يجب أن أضبط Total Training Steps قبل بدء الجدولة.
- I have to run learning rate experiments. / لا بد من إجراء Learning Rate Experiments.

---

# ADR-008: Fixed-Length Training Windows
# Fixed-Length Training Windows

## Status

Accepted.

## Context | السياق

**English:** I need to turn a long corpus into fixed-size batches.

**العربية:** أحتاج إلى تحويل Corpus طويل إلى Batches ثابتة الحجم.

## Decision | القرار

**English:** A fixed context length, starting with a stride equal to 256:

**العربية:** Context Length ثابت، مع البدء بـ Stride يساوي 256:

```text
Sequence Length = 256
```

## Alternatives | البدائل

- Variable-length batches
- Overlapping sliding windows
- Dynamic padding

## Rationale | المبررات

**English:** Fixed-length windows simplify:

- Batching
- Attention masking
- GPU memory estimation
- The training loop

**العربية:** Fixed-Length Windows تبسّط:

- Batching
- Attention Masking
- GPU Memory Estimation
- Training Loop

## Consequences | النتائج

- I may lose some context between windows. / قد أفقد بعض السياق بين النوافذ.
- I must preserve document boundaries. / يجب أن أحافظ على حدود الوثائق.
- I must avoid windows that cross the train/validation boundary. / يجب أن أتجنب إنشاء نوافذ تعبر حدود Train/Validation.
- I can try a smaller stride later. / أستطيع تجربة Stride أصغر لاحقاً.

---

# ADR-009: Mixed Precision and Gradient Accumulation
# Mixed Precision وGradient Accumulation

## Status

Accepted.

## Context | السياق

**English:** My VRAM is limited compared to what large models need.

**العربية:** VRAM عندي محدودة مقارنة بما تحتاجه النماذج الكبيرة.

## Decision | القرار

**English:** I'll support mixed precision and use gradient accumulation when needed. The setup depends on what my GPU actually supports:

- BF16 if supported.
- FP16 with GradScaler when needed.
- FP32 as the reference for comparison.

**العربية:** سأدعم Mixed Precision وأستخدم Gradient Accumulation عند الحاجة. الإعداد يعتمد على دعم GPU الفعلي:

- BF16 إذا كان مدعوماً.
- FP16 مع GradScaler عند الحاجة.
- FP32 كمرجع للمقارنة.

## Alternatives | البدائل

- FP32 only
- Simply increasing the batch size
- Always shrinking the model

## Rationale | المبررات

**English:** Mixed precision cuts memory use for some operations, while gradient accumulation lets me raise the effective batch size without raising the micro batch size.

**العربية:** Mixed Precision يقلل استهلاك الذاكرة لبعض العمليات، بينما Gradient Accumulation يسمح بزيادة Effective Batch Size دون زيادة Micro Batch Size.

## Consequences | النتائج

- A more complex training loop. / زيادة تعقيد Training Loop.
- I must handle GradScaler correctly. / ضرورة التعامل الصحيح مع GradScaler.
- I must test numerical stability. / ضرورة اختبار Numerical Stability.
- I should measure the real memory use rather than assume a specific saving. / يجب أن أقيس الاستهلاك الفعلي بدلاً من افتراض مقدار توفير محدد.

---

# ADR-010: Separating Training and Generation
# فصل Training وGeneration

## Status

Accepted.

## Context | السياق

**English:** Training and generation use the same model, but each has a different run cycle.

**العربية:** التدريب والتوليد يستخدمان النموذج نفسه، لكن لكل منهما دورة تشغيل مختلفة.

## Decision | القرار

**English:** I'm separating the generation engine from the training engine.

**العربية:** أفصل Generation Engine عن Training Engine.

```text
Training Engine
      |
      v
Checkpoint
      |
      v
Generation Engine
      |
      v
Streamlit
```

## Rationale | المبررات

- Easier testing. / سهولة الاختبار.
- Separation of responsibilities. / فصل المسؤوليات.
- Weights can't be updated during inference. / منع تحديث الأوزان أثناء Inference.
- I can run the model independently of the training pipeline. / إمكانية تشغيل النموذج مستقلاً عن Training Pipeline.

## Consequences | النتائج

- I need to load a checkpoint. / الحاجة إلى تحميل Checkpoint.
- The tokenizer and model config must match. / ضرورة تطابق Tokenizer وModel Config.
- I need to put the model in eval mode. / الحاجة إلى وضع النموذج في eval mode.
- I use inference_mode to avoid building a computation graph. / استخدام inference_mode لتجنب بناء Computation Graph.

---

# 2. Summary of My Final Decisions | ملخص القرارات النهائية

| ID | Decision / القرار | Status / الحالة |
|---|---|---|
| ADR-001 | Custom BPE Tokenizer | Accepted |
| ADR-002 | Custom PyTorch Transformer | Accepted |
| ADR-003 | 8–15M Parameters | Accepted |
| ADR-004 | Random Initialization | Accepted |
| ADR-005 | Pre-LayerNorm | Accepted |
| ADR-006 | Learned Positional Embeddings | Accepted |
| ADR-007 | AdamW + Cosine Schedule | Accepted |
| ADR-008 | Fixed-Length Windows | Accepted |
| ADR-009 | Mixed Precision | Accepted |
| ADR-010 | Separate Generation Engine | Accepted |

---

# 3. Decisions I'm Postponing | القرارات المؤجلة

**English:** These are deferred until after version one:

1. Rotary Positional Embeddings
2. RMSNorm
3. Weight tying between the embeddings and the LM head
4. Flash Attention
5. A longer context length
6. More Transformer layers
7. Training a model specialized in Algerian dialects
8. Fine-tuning, to compare results against a from-scratch model
9. Distributed training
10. Retrieval-Augmented Generation

I won't bring in any of these before version one is stable, so my experiment results stay comparable.

**العربية:** هذه القرارات مؤجلة إلى ما بعد النسخة الأولى:

1. استخدام Rotary Positional Embeddings
2. استخدام RMSNorm
3. Weight Tying بين Embeddings وLM Head
4. استخدام Flash Attention
5. زيادة Context Length
6. زيادة عدد Transformer Layers
7. تدريب نموذج متخصص باللهجات الجزائرية
8. استخدام Fine-tuning لمقارنة النتائج مع نموذج من الصفر
9. استخدام Distributed Training
10. إضافة Retrieval-Augmented Generation

لن أُدخل أياً من هذه التغييرات قبل استقرار النسخة الأولى، حتى تبقى نتائج تجاربي قابلة للمقارنة.

---

# 4. My Final Engineering Principle | المبدأ الهندسي الأخير

**English:** Every addition to Mini Arabic GPT has to be based on measurement and experiment, not on the assumption that a more complicated architecture is automatically better.

My priorities, in order:

1. Correctness
2. Reproducibility
3. Data Quality
4. Training Stability
5. Evaluation
6. Performance Optimization
7. Feature Expansion

My final goal is a small, independent Arabic language model that I understand from the inside, that I can train locally, and that I can keep developing for research.

**العربية:** يجب أن تكون كل إضافة إلى Mini Arabic GPT مبنية على قياس وتجربة، وليس على افتراض أن المعمارية الأكثر تعقيداً ستكون بالضرورة أفضل.

أولوياتي بالترتيب:

1. Correctness
2. Reproducibility
3. Data Quality
4. Training Stability
5. Evaluation
6. Performance Optimization
7. Feature Expansion

هدفي النهائي هو بناء نموذج لغوي عربي صغير مستقل، أفهمه من الداخل، وأستطيع تدريبه محلياً، وأستطيع تطويره بحثياً.