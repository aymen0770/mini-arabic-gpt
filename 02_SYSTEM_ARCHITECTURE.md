# Mini Arabic GPT — System Architecture & Technical Design
# معمارية Mini Arabic GPT — التصميم التقني وبنية النظام

> **Project Overview:** This document describes the architecture, components, data flow, training process, and implementation requirements of Mini Arabic GPT. It serves as the technical reference for developing, testing, and maintaining the system.
>
> **نظرة عامة على المشروع:** يوضّح هذا المستند معمارية Mini Arabic GPT ومكوناته وتدفق البيانات وآلية التدريب ومتطلبات التنفيذ. ويُستخدم كمرجع تقني لتطوير النظام واختباره وصيانته.

---

# 1. System Overview | نظرة عامة على النظام

## English

Mini Arabic GPT is a lightweight Arabic language model built from scratch using PyTorch. It follows a decoder-only Transformer architecture, with each major component implemented as part of the project rather than relying on a ready-made GPT model.

The system is organized into six main subsystems:

1. **Arabic Corpus Management:** Handles Arabic text collection, cleaning, normalization, and dataset preparation.
2. **Custom BPE Tokenizer:** Converts Arabic text into subword tokens and maps them to numerical token IDs.
3. **Transformer Language Model:** Implements the decoder-only neural network responsible for learning linguistic patterns and predicting the next token.
4. **Training Engine:** Manages model optimization, gradient updates, learning-rate scheduling, and checkpoint management.
5. **Evaluation & Generation Engine:** Measures model performance and handles autoregressive text generation.
6. **Local Application Interface:** Provides a local interface for interacting with the trained model through Streamlit.

Each subsystem has a clearly defined responsibility and communicates with the others through structured inputs and outputs.

## العربية

Mini Arabic GPT هو نموذج لغوي عربي خفيف يتم بناؤه من الصفر باستخدام PyTorch. يعتمد على معمارية Decoder-only Transformer، مع تنفيذ المكونات الأساسية للنموذج ضمن المشروع بدلاً من الاعتماد على نموذج GPT جاهز.

يتكوّن النظام من ستة أنظمة فرعية رئيسية:

1. **إدارة النصوص العربية (Arabic Corpus Management):** مسؤولة عن جمع النصوص العربية وتنظيفها وتوحيد تنسيقها وتجهيز مجموعات البيانات.
2. **المحلّل اللغوي المخصص (Custom BPE Tokenizer):** يحوّل النصوص العربية إلى Subword Tokens ثم يربطها بمعرفات رقمية (Token IDs).
3. **النموذج اللغوي (Transformer Language Model):** ينفّذ الشبكة العصبية المعتمدة على Decoder-only Transformer، والمسؤولة عن تعلم الأنماط اللغوية وتوقع الرمز التالي.
4. **محرك التدريب (Training Engine):** يدير تحسين النموذج وتحديث Gradients وجدولة Learning Rate وإدارة Checkpoints.
5. **محرك التقييم والتوليد (Evaluation & Generation Engine):** يقيس أداء النموذج ويتولى عملية توليد النصوص بشكل Autoregressive.
6. **واجهة التطبيق المحلية (Local Application Interface):** توفر واجهة محلية للتفاعل مع النموذج المدرّب باستخدام Streamlit.

يمتلك كل نظام فرعي مسؤولية محددة، ويتم التواصل بين هذه الأنظمة من خلال مدخلات ومخرجات منظمة.

### High-Level Architecture | المعمارية العامة

```text
                   ARABIC CORPUS
                         |
                         v
                DATA PREPROCESSING
                         |
                         v
                  CUSTOM BPE
                    TOKENIZER
                         |
                         v
                  TOKEN ID STREAM
                         |
                         v
              TRAINING DATASET
                         |
                         v
              MINI ARABIC GPT MODEL
                         |
                 +-------+-------+
                 |               |
                 v               v
             TRAINING       EVALUATION
                 |               |
                 v               v
             CHECKPOINT      METRICS
                 |
                 v
             GENERATION
                 |
                 v
             STREAMLIT UI
```

---

# 2. Model Configuration | إعدادات النموذج

## English

The model uses a compact baseline configuration designed for experimentation and local training. These settings define the model's vocabulary size, context window, network depth, hidden dimensions, and regularization parameters.

The configuration can be adjusted during development based on training results, available hardware, and evaluation performance.

| Parameter | Value |
|---|---:|
| Vocabulary Size | 8,192 |
| Context Length | 256 |
| Number of Layers | 4 |
| Embedding Dimension | 320 |
| Number of Heads | 4 |
| Head Dimension | 80 |
| Feed Forward Dimension | 1,280 |
| Dropout | 0.1 |
| Architecture | Decoder-only |
| Normalization | Pre-LayerNorm |
| Position Encoding | Learned Absolute |
| Activation | GELU |
| Bias | False in the main Linear layers |
| LM Head | Untied |
| Weight Initialization | Random |

## العربية

يعتمد النموذج على إعدادات أساسية صغيرة الحجم، ومناسبة للتجارب والتدريب محلياً. تحدد هذه الإعدادات حجم القاموس وطول السياق وعمق الشبكة والأبعاد الداخلية ومعاملات Regularization.

يمكن تعديل هذه القيم أثناء التطوير وفقاً لنتائج التدريب وإمكانات الأجهزة وأداء النموذج أثناء التقييم.

| Parameter | Value |
|---|---:|
| Vocabulary Size | 8,192 |
| Context Length | 256 |
| Number of Layers | 4 |
| Embedding Dimension | 320 |
| Number of Heads | 4 |
| Head Dimension | 80 |
| Feed Forward Dimension | 1,280 |
| Dropout | 0.1 |
| Architecture | Decoder-only |
| Normalization | Pre-LayerNorm |
| Position Encoding | Learned Absolute |
| Activation | GELU |
| Bias | False في طبقات Linear الرئيسية |
| LM Head | Untied |
| Weight Initialization | Random |

### Why Embedding Dimension = 320? | سبب اختيار Embedding Dimension بحجم 320

**English**

An embedding dimension of 320 provides a convenient division across the four attention heads, resulting in a head dimension of 80.

```text
Head Dimension = 320 / 4 = 80
```

This configuration keeps the model relatively compact while providing sufficient representation capacity for experimentation.

The LM Head uses independent weights rather than sharing the token embedding matrix. This design is referred to as an untied language modeling head.

**العربية**

يسمح Embedding Dimension بحجم 320 بتقسيم الأبعاد بالتساوي على أربعة Attention Heads، بحيث يحصل كل Head على 80 بُعداً.

```text
Head Dimension = 320 / 4 = 80
```

يساعد هذا الإعداد على الحفاظ على حجم النموذج صغيراً نسبياً، مع توفير سعة تمثيل مناسبة للتجارب.

تستخدم LM Head أوزاناً مستقلة بدلاً من مشاركة مصفوفة Token Embeddings، ويُعرف هذا التصميم باسم Untied Language Modeling Head.

### Parameter Count Estimation | تقدير عدد المعاملات

**English**

The approximate parameter count can be calculated by examining each model component separately. This estimate provides a reference for verifying the actual number of parameters after implementation.

**العربية**

يمكن تقدير عدد Parameters من خلال حساب معاملات كل مكوّن من مكونات النموذج بشكل منفصل. ويُستخدم هذا التقدير كقيمة مرجعية للتحقق من العدد الفعلي بعد تنفيذ النموذج.

#### Token Embeddings

```text
8192 × 320 = 2,621,440
```

#### Positional Embeddings

```text
256 × 320 = 81,920
```

#### One Transformer Block

**Attention:**

```text
QKV Projection = 3 × 320 × 320
Output Projection = 320 × 320

Total = 409,600
```

**Feed Forward Network:**

```text
320 × 1280 + 1280 × 320

Total = 819,200
```

**LayerNorm Parameters:**

```text
2 × 2 × 320 = 1,280
```

**Approximate total for one block:**

```text
409,600 + 819,200 + 1,280

Total = 1,230,080
```

#### Four Transformer Blocks

```text
4 × 1,230,080 = 4,920,320
```

#### Language Modeling Head

```text
320 × 8192 = 2,621,440
```

#### Approximate Total Parameters

```text
Token Embeddings       2,621,440
Position Embeddings       81,920
Transformer Blocks     4,920,320
Final LayerNorm              640
LM Head               2,621,440
--------------------------------
Total                 10,245,760
```

**English**

The estimated model size is approximately 10.25 million parameters.

The actual parameter count depends on implementation details, including bias configuration and normalization layers. The final count must be verified directly using PyTorch:

```python
sum(p.numel() for p in model.parameters())
```

**العربية**

يُقدّر الحجم الإجمالي للنموذج بحوالي 10.25 مليون Parameter.

يعتمد العدد الفعلي على تفاصيل التنفيذ، بما في ذلك إعدادات Bias وطبقات Normalization. لذلك يجب التحقق من العدد النهائي مباشرة باستخدام PyTorch:

```python
sum(p.numel() for p in model.parameters())
```

---

# 3. Transformer Architecture Components | مكونات معمارية Transformer

The model is composed of several interconnected components. Each component performs a specific operation while preserving the tensor dimensions required by the next stage.

يتكوّن النموذج من مجموعة من المكونات المترابطة، حيث ينفذ كل مكوّن عملية محددة مع الحفاظ على أبعاد Tensors المطلوبة للمرحلة التالية.

## 3.1 Token Embeddings

**English**

The Token Embedding layer converts input token IDs into dense numerical vectors that can be processed by the neural network.

Each token ID is mapped to a learnable vector with 320 dimensions.

**Input:**

```text
input_ids: [B, T]
```

**Output:**

```text
token_embeddings: [B, T, D]
```

Where:

- B: Batch Size
- T: Sequence Length
- D: Embedding Dimension

Configuration:

```text
Vocabulary Size = 8192
Embedding Dimension = 320
```

**العربية**

تقوم Token Embedding Layer بتحويل Token IDs إلى متجهات رقمية كثيفة يمكن للشبكة العصبية معالجتها.

يتم ربط كل Token ID بمتجه قابل للتعلّم يتكون من 320 بُعداً.

**المدخل:**

```text
input_ids: [B, T]
```

**المخرج:**

```text
token_embeddings: [B, T, D]
```

حيث:

- B: حجم الدفعة (Batch Size)
- T: طول التسلسل (Sequence Length)
- D: بُعد التمثيل (Embedding Dimension)

الإعدادات:

```text
Vocabulary Size = 8192
Embedding Dimension = 320
```

## 3.2 Positional Embeddings

**English**

Transformers do not inherently preserve token order in the same way recurrent neural networks process sequential data. Positional information must therefore be introduced explicitly.

The model uses learned absolute positional embeddings. Each position within the context window has an associated learnable vector.

```text
position_ids: [T]
position_embeddings: [T, D]
```

Token and positional embeddings are combined through element-wise addition:

```text
x = token_embeddings + position_embeddings
```

The resulting tensor maintains the following shape:

```text
[B, T, D]
```

Sequences longer than the configured context length of 256 tokens must be rejected during both training and generation.

**العربية**

لا تحتفظ نماذج Transformer بترتيب الرموز بشكل تلقائي بالطريقة نفسها التي تعالج بها الشبكات العصبية المتكررة البيانات المتسلسلة. لذلك يجب إضافة معلومات الموقع بشكل صريح.

يستخدم النموذج Learned Absolute Positional Embeddings، بحيث يمتلك كل موقع داخل Context Window متجهاً خاصاً قابلاً للتعلّم.

```text
position_ids: [T]
position_embeddings: [T, D]
```

يتم دمج Token Embeddings مع Positional Embeddings باستخدام عملية الجمع:

```text
x = token_embeddings + position_embeddings
```

ويظل شكل Tensor الناتج كما يلي:

```text
[B, T, D]
```

يجب رفض أي Sequence يتجاوز Context Length المحدد بـ 256 Token، سواء أثناء التدريب أو التوليد.

## 3.3 Pre-LayerNorm

**English**

The Transformer uses Pre-LayerNorm instead of Post-LayerNorm.

This configuration offers several advantages:

- Generally improves training stability, particularly with random initialization.
- Supports gradient flow through deep network structures.
- Applies normalization before each sub-layer while preserving residual connections.

The structure of each Transformer block is:

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

The same structure is applied consistently across all four Transformer blocks.

**العربية**

يعتمد النموذج على Pre-LayerNorm بدلاً من Post-LayerNorm.

يوفر هذا التصميم عدة مزايا:

- تحسين استقرار التدريب بشكل عام، خصوصاً عند استخدام Random Initialization.
- المساعدة في انتقال Gradients داخل الشبكات العميقة.
- تطبيق Normalization قبل كل Sub-layer مع الحفاظ على Residual Connections.

تكون بنية كل Transformer Block كما يلي:

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

يتم تطبيق البنية نفسها في جميع Transformer Blocks الأربعة.

## 3.4 Causal Self-Attention

**English**

Causal Self-Attention is responsible for allowing each token to attend only to itself and previous tokens.

Future tokens must remain inaccessible to prevent information leakage during autoregressive language modeling.

The following dimensions represent a typical forward pass:

```text
B = 4
T = 256
D = 320
H = 4
Head Dim = 80
```

**العربية**

تتولى Causal Self-Attention السماح لكل Token بالانتباه إلى نفسه والرموز السابقة فقط.

يجب منع الوصول إلى الرموز المستقبلية لتجنب تسرب المعلومات أثناء Autoregressive Language Modeling.

تمثل الأبعاد التالية مثالاً لعملية Forward Pass:

```text
B = 4
T = 256
D = 320
H = 4
Head Dim = 80
```

### Step 1: QKV Projection

```text
Input: [4, 256, 320]

QKV: [4, 256, 960]
```

The output dimension is tripled to generate Query, Key, and Value representations.

### Step 2: Split Q, K, and V

```text
Q: [4, 256, 320]
K: [4, 256, 320]
V: [4, 256, 320]
```

### Step 3: Split into Attention Heads

```text
Q: [4, 4, 256, 80]
K: [4, 4, 256, 80]
V: [4, 4, 256, 80]
```

### Step 4: Attention Score Calculation

```text
Q × K^T
```

Output:

```text
[4, 4, 256, 256]
```

### Step 5: Scaling

```text
Attention Scores / sqrt(80)
```

### Step 6: Causal Masking

A lower-triangular mask prevents each position from accessing future positions.

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

- 1: Allowed attention.
- 0: Blocked attention.

Blocked scores are replaced with negative infinity before Softmax.

### Step 7: Softmax

```text
Attention Weights: [4, 4, 256, 256]
```

### Step 8: Weighted Value Calculation

```text
Attention Output: [4, 4, 256, 80]
```

### Step 9: Merge Attention Heads

```text
[4, 256, 320]
```

### Step 10: Output Projection

```text
[4, 256, 320]
```

**العربية**

### الخطوة 1: QKV Projection

```text
Input: [4, 256, 320]

QKV: [4, 256, 960]
```

يتم مضاعفة البُعد الأخير لإنتاج تمثيلات Query وKey وValue.

### الخطوة 2: فصل Q وK وV

```text
Q: [4, 256, 320]
K: [4, 256, 320]
V: [4, 256, 320]
```

### الخطوة 3: تقسيم Attention Heads

```text
Q: [4, 4, 256, 80]
K: [4, 4, 256, 80]
V: [4, 4, 256, 80]
```

### الخطوة 4: حساب Attention Scores

```text
Q × K^T
```

الناتج:

```text
[4, 4, 256, 256]
```

### الخطوة 5: Scaling

```text
Attention Scores / sqrt(80)
```

### الخطوة 6: تطبيق Causal Mask

يمنع Lower Triangular Mask كل موقع من الوصول إلى المواقع المستقبلية.

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

- 1: الانتباه مسموح.
- 0: الانتباه محجوب.

يتم استبدال القيم المحجوبة بقيمة سالبة لا نهائية قبل تطبيق Softmax.

### الخطوة 7: Softmax

```text
Attention Weights: [4, 4, 256, 256]
```

### الخطوة 8: حساب Weighted Values

```text
Attention Output: [4, 4, 256, 80]
```

### الخطوة 9: دمج Attention Heads

```text
[4, 256, 320]
```

### الخطوة 10: Output Projection

```text
[4, 256, 320]
```

## 3.5 Feed Forward Network

**English**

The Feed Forward Network processes each token representation independently after the attention operation.

It consists of two Linear layers with GELU activation between them.

```text
D = 320
FFN = 1280
```

Architecture:

```text
[B, T, 320]
      |
      v
Linear(320, 1280)
      |
      v
GELU
      |
      v
Linear(1280, 320)
      |
      v
[B, T, 320]
```

**العربية**

تقوم Feed Forward Network بمعالجة تمثيل كل Token بشكل مستقل بعد انتهاء عملية Attention.

تتكون من طبقتين Linear، مع استخدام GELU بينهما.

```text
D = 320
FFN = 1280
```

البنية:

```text
[B, T, 320]
      |
      v
Linear(320, 1280)
      |
      v
GELU
      |
      v
Linear(1280, 320)
      |
      v
[B, T, 320]
```

## 3.6 Residual Connections

**English**

Residual connections preserve information across Transformer sub-layers and support gradient propagation during training.

With Pre-LayerNorm, the residual operations are:

```text
x = x + attention_output
x = x + ffn_output
```

**العربية**

تساعد Residual Connections على الحفاظ على المعلومات أثناء مرورها عبر Transformer Sub-layers، كما تدعم انتقال Gradients أثناء التدريب.

مع Pre-LayerNorm، تكون العمليات كما يلي:

```text
x = x + attention_output
x = x + ffn_output
```

## 3.7 Final LayerNorm

**English**

After the final Transformer block, a final LayerNorm is applied to normalize the resulting hidden representations.

```text
x = LayerNorm(x)
```

Output shape:

```text
[B, T, 320]
```

**العربية**

بعد آخر Transformer Block، يتم تطبيق LayerNorm نهائية لتطبيع Hidden Representations الناتجة.

```text
x = LayerNorm(x)
```

شكل الناتج:

```text
[B, T, 320]
```

## 3.8 Language Modeling Head

**English**

The Language Modeling Head projects the hidden representation of every sequence position into vocabulary-sized logits.

With a vocabulary size of 8,192, the output layer is:

```text
Linear(320, 8192)
```

Output:

```text
Logits: [B, T, 8192]
```

Softmax is not applied inside the model during training. Raw logits are passed directly to PyTorch CrossEntropyLoss, which handles the required log-softmax operation internally.

**العربية**

تقوم Language Modeling Head بتحويل Hidden Representation لكل موقع في التسلسل إلى Logits بعدد يساوي Vocabulary Size.

بما أن حجم القاموس يساوي 8,192، تكون طبقة الإخراج:

```text
Linear(320, 8192)
```

الناتج:

```text
Logits: [B, T, 8192]
```

لا يتم تطبيق Softmax داخل النموذج أثناء التدريب. يتم تمرير Raw Logits مباشرة إلى CrossEntropyLoss في PyTorch، والتي تتولى داخلياً تنفيذ عملية Log-Softmax المطلوبة.

---

# 4. Data & Tensor Flow | تدفق البيانات والـ Tensors

## Example Input | مثال على المدخل

**English**

A sample Arabic sentence passes through Unicode normalization and tokenization before entering the model.

Example:

```text
اللغة العربية جميلة
```

Illustrative tokenization output:

```text
[125, 872, 19, 442, 71]
```

These token IDs are examples only. Actual IDs depend on the trained BPE tokenizer and its vocabulary.

**العربية**

تمر الجملة العربية بمرحلة Unicode Normalization ثم Tokenization قبل إدخالها إلى النموذج.

مثال:

```text
اللغة العربية جميلة
```

ناتج Tokenization توضيحي:

```text
[125, 872, 19, 442, 71]
```

هذه المعرفات أمثلة فقط، أما القيم الفعلية فتعتمد على BPE Tokenizer المدرّب والقاموس الخاص به.

## Tensor Flow

| Stage / المرحلة | Tensor Shape |
|---|---|
| Input IDs | [B, T] |
| Token Embeddings | [B, T, 320] |
| Position Embeddings | [T, 320] |
| Combined Embeddings | [B, T, 320] |
| QKV Projection | [B, T, 960] |
| Q/K/V per head | [B, 4, T, 80] |
| Attention Scores | [B, 4, T, T] |
| Attention Output | [B, T, 320] |
| FFN Hidden | [B, T, 1280] |
| Transformer Output | [B, T, 320] |
| Final Norm | [B, T, 320] |
| LM Logits | [B, T, 8192] |

## Complete Data Flow

```text
Raw Arabic Text
      |
      v
Unicode Normalization
      |
      v
BPE Tokenization
      |
      v
Token IDs
      |
      v
Input / Target Shift
      |
      v
Token Embedding
      |
      +---- Position Embedding
      |
      v
Transformer Block 1
      |
      v
Transformer Block 2
      |
      v
Transformer Block 3
      |
      v
Transformer Block 4
      |
      v
Final LayerNorm
      |
      v
LM Head
      |
      v
Next Token Logits
      |
      v
Sampling
      |
      v
Next Token
```

---

# 5. Training Objective | هدف التدريب

## English

The model is trained using causal language modeling.

The objective is to predict each next token based only on the tokens that precede it.

Given the following sequence:

```text
x = [A, B, C, D, E]
```

The input and target sequences are created through a one-token shift:

```text
Input  = [A, B, C, D]
Target = [B, C, D, E]
```

The model learns the following conditional probabilities:

```text
P(B | A)
P(C | A, B)
P(D | A, B, C)
P(E | A, B, C, D)
```

This process enables the model to learn linguistic patterns and generate text autoregressively.

## العربية

يتم تدريب النموذج باستخدام Causal Language Modeling.

الهدف هو توقع كل Token اعتماداً فقط على الرموز التي تسبقه.

باستخدام التسلسل التالي:

```text
x = [A, B, C, D, E]
```

يتم إنشاء Input وTarget من خلال إزاحة التسلسل بمقدار Token واحد:

```text
Input  = [A, B, C, D]
Target = [B, C, D, E]
```

يتعلم النموذج الاحتمالات الشرطية التالية:

```text
P(B | A)
P(C | A, B)
P(D | A, B, C)
P(E | A, B, C, D)
```

تساعد هذه العملية النموذج على تعلم الأنماط اللغوية وتوليد النصوص بشكل Autoregressive.

## Cross Entropy Loss

**English**

Cross Entropy Loss measures the difference between predicted token distributions and the actual target tokens.

```text
Loss = CrossEntropy(Logits, Targets)
```

The loss is calculated across the target positions and minimized through backpropagation and optimizer updates.

If padding is present in a batch, padded positions must be excluded from the loss using an appropriate ignore index.

The baseline training pipeline uses fixed-length blocks, reducing the need for padding in ordinary batches.

**العربية**

تقوم Cross Entropy Loss بقياس الفرق بين توزيعات الـ Tokens المتوقعة والرموز الصحيحة الموجودة في Targets.

```text
Loss = CrossEntropy(Logits, Targets)
```

يتم حساب Loss عبر مواقع Target ثم تقليلها من خلال Backpropagation وتحديثات Optimizer.

إذا احتوى Batch على Padding، يجب استبعاد المواقع المضافة من حساب Loss باستخدام Ignore Index مناسب.

تعتمد بنية التدريب الأساسية على Fixed-Length Blocks، مما يقلل الحاجة إلى Padding في الدفعات العادية.

---

# 6. Training Engine | محرك التدريب

## English

The Training Engine manages the complete model optimization process.

It receives batches of tokenized text, performs forward propagation, calculates the training loss, computes gradients, updates model parameters, and saves checkpoints.

Training pipeline:

```text
                 TRAINING DATA
                       |
                       v
                   DATALOADER
                       |
                       v
                  INPUT / TARGET
                       |
                       v
                  GPT FORWARD
                       |
                       v
                  CROSS ENTROPY
                       |
                       v
                  BACKPROPAGATION
                       |
                       v
                  GRADIENT CLIPPING
                       |
                       v
                   ADAMW STEP
                       |
                       v
                  LR SCHEDULER
                       |
                       v
                   CHECKPOINT
```

## العربية

يتولى Training Engine إدارة عملية تحسين النموذج بالكامل.

يستقبل دفعات النصوص بعد تحويلها إلى Tokens، وينفذ Forward Propagation، ثم يحسب Training Loss ويستخرج Gradients ويحدّث Parameters ويحفظ Checkpoints.

مخطط التدريب:

```text
                 TRAINING DATA
                       |
                       v
                   DATALOADER
                       |
                       v
                  INPUT / TARGET
                       |
                       v
                  GPT FORWARD
                       |
                       v
                  CROSS ENTROPY
                       |
                       v
                  BACKPROPAGATION
                       |
                       v
                  GRADIENT CLIPPING
                       |
                       v
                   ADAMW STEP
                       |
                       v
                  LR SCHEDULER
                       |
                       v
                   CHECKPOINT
```

## Optimizer Configuration

**English**

AdamW is used as the initial optimizer.

| Parameter | Value |
|---|---:|
| Learning Rate | 3e-4 |
| Betas | (0.9, 0.95) |
| Weight Decay | 0.1 |
| Gradient Clip | 1.0 |
| Warmup | 5% of total steps |
| Scheduler | Cosine Decay |

These values serve as initial hyperparameters and should be evaluated against training and validation performance.

Learning-rate warmup is applied during the initial training steps, followed by cosine decay.

Before starting a full training run, the learning rate should be tested on a smaller subset of the training dataset to identify potential optimization issues.

**العربية**

يتم استخدام AdamW كـ Optimizer أساسي في المرحلة الأولى.

| Parameter | Value |
|---|---:|
| Learning Rate | 3e-4 |
| Betas | (0.9, 0.95) |
| Weight Decay | 0.1 |
| Gradient Clip | 1.0 |
| Warmup | 5% من إجمالي Steps |
| Scheduler | Cosine Decay |

تمثل هذه القيم Hyperparameters أولية، ويجب تقييمها بالاعتماد على نتائج Training وValidation.

يتم تطبيق Learning Rate Warmup خلال الخطوات الأولى من التدريب، ثم الانتقال إلى Cosine Decay.

قبل بدء تدريب كامل، يجب اختبار Learning Rate على مجموعة أصغر من بيانات التدريب لاكتشاف مشاكل Optimization المحتملة.

---

# 7. Generation Engine | محرك التوليد

## English

The Generation Engine handles autoregressive text generation by predicting and selecting one token at a time.

The process starts by encoding the input prompt using the trained tokenizer. The resulting token IDs are passed to the model, which produces logits for the next token.

The generation pipeline consists of the following steps:

1. Encode the input prompt using the tokenizer.
2. Pass the available context through the model.
3. Extract logits corresponding to the last sequence position.
4. Apply temperature scaling.
5. Apply Top-k filtering.
6. Convert the filtered logits into probabilities.
7. Sample the next token.
8. Append the selected token to the context.
9. Repeat until EOS or the maximum generation length is reached.

## العربية

يتولى Generation Engine عملية توليد النصوص بشكل Autoregressive، وذلك من خلال توقع واختيار Token واحد في كل خطوة.

تبدأ العملية بتحويل Prompt إلى Token IDs باستخدام Tokenizer المدرّب. بعد ذلك يتم تمرير المعرفات إلى النموذج لإنتاج Logits الخاصة بالرمز التالي.

تتكون عملية التوليد من الخطوات التالية:

1. تحويل Prompt إلى Tokens باستخدام Tokenizer.
2. تمرير السياق المتاح إلى النموذج.
3. استخراج Logits الخاصة بآخر موقع في التسلسل.
4. تطبيق Temperature Scaling.
5. تطبيق Top-k Filtering.
6. تحويل Logits المصفاة إلى احتمالات.
7. اختيار Token التالي.
8. إضافة Token المختار إلى السياق.
9. تكرار العملية حتى ظهور EOS أو الوصول إلى الحد الأقصى للتوليد.

## Temperature

**English**

Temperature controls the randomness of token selection.

```text
logits = logits / temperature
```

| Temperature | Behavior |
|---|---|
| 0.3 | Conservative generation |
| 0.7 | Balanced generation |
| 1.0 | Original probability distribution |
| 1.2 | Increased diversity |

Lower temperatures generally produce more predictable outputs, while higher temperatures increase output diversity.

**العربية**

تتحكم Temperature في مستوى العشوائية أثناء اختيار الـ Token التالي.

```text
logits = logits / temperature
```

| Temperature | السلوك |
|---|---|
| 0.3 | توليد محافظ |
| 0.7 | توليد متوازن |
| 1.0 | التوزيع الاحتمالي الأصلي |
| 1.2 | تنوع أكبر في النتائج |

تؤدي القيم المنخفضة عادةً إلى نتائج أكثر قابلية للتوقع، بينما تزيد القيم المرتفعة من تنوع النصوص الناتجة.

## Top-k Sampling

**English**

Top-k sampling restricts token selection to the K tokens with the highest logits.

All other tokens are excluded from the sampling distribution.

Initial configuration:

```text
Top-k = 40
```

The sampling behavior should be evaluated using different K values to determine their effect on generation quality and diversity.

Unwanted special tokens, such as PAD and BOS, must be excluded from normal generation. EOS remains available as a valid stopping token.

**العربية**

تعمل Top-k Sampling على حصر اختيار الـ Token في أعلى K Tokens من حيث Logits.

يتم استبعاد جميع الرموز الأخرى من التوزيع المستخدم في Sampling.

الإعداد الأولي:

```text
Top-k = 40
```

يجب اختبار قيم K مختلفة لتحديد تأثيرها على جودة التوليد وتنوع النصوص.

يجب منع الرموز الخاصة غير المرغوبة مثل PAD وBOS من الظهور أثناء التوليد العادي، مع السماح باستخدام EOS كرمز لإنهاء عملية التوليد.

## Context Management

**English**

The model supports a maximum context length of 256 tokens.

When the generation context exceeds this limit, only the most recent 256 tokens are retained:

```python
context = context[-256:]
```

This ensures that the model input remains within the supported positional embedding range.

Token order must remain unchanged, and causal masking must prevent access to future information throughout generation.

**العربية**

يدعم النموذج Context Length أقصى يساوي 256 Token.

عندما يتجاوز السياق هذا الحد أثناء التوليد، يتم الاحتفاظ بآخر 256 Token فقط:

```python
context = context[-256:]
```

يضمن ذلك بقاء مدخلات النموذج ضمن النطاق المدعوم بواسطة Positional Embeddings.

يجب الحفاظ على ترتيب Tokens، مع ضمان استمرار عمل Causal Mask لمنع الوصول إلى المعلومات المستقبلية أثناء التوليد.

---

# 8. Streamlit Application | تطبيق Streamlit

## English

The local application provides a simple interface for interacting with the trained model.

Streamlit is used to expose the generation functionality without requiring an external API or remote inference service.

The interface includes:

- Text prompt input.
- Generate button.
- Temperature slider.
- Top-k selector.
- Maximum new tokens configuration.
- Generated text display.
- Model information.
- Checkpoint selection.

## العربية

يوفر التطبيق المحلي واجهة بسيطة للتفاعل مع النموذج بعد تدريبه.

يتم استخدام Streamlit لعرض وظائف التوليد دون الحاجة إلى External API أو خدمة Inference خارجية.

تتضمن الواجهة:

- مساحة لإدخال Prompt نصي.
- زر Generate.
- Slider للتحكم في Temperature.
- خيار تحديد Top-k.
- إعداد Maximum New Tokens.
- مساحة لعرض النص الناتج.
- معلومات النموذج.
- إمكانية اختيار Checkpoint.

### Application Flow

```text
User Prompt
     |
     v
Tokenizer Encode
     |
     v
Model Inference
     |
     v
Sampling
     |
     v
Tokenizer Decode
     |
     v
Generated Arabic Text
```

### Running the Application

```bash
streamlit run app/app.py
```

**English**

The model should be loaded only once using Streamlit caching to avoid repeated checkpoint loading during user interactions.

Inference should run in evaluation mode with gradient computation disabled:

```python
model.eval()

with torch.inference_mode():
    ...
```

This reduces unnecessary computation and ensures that dropout is disabled during generation.

**العربية**

يجب تحميل النموذج مرة واحدة فقط باستخدام Streamlit Caching لتجنب إعادة تحميل Checkpoint مع كل تفاعل من المستخدم.

يجب تنفيذ Inference باستخدام Evaluation Mode مع تعطيل حساب Gradients:

```python
model.eval()

with torch.inference_mode():
    ...
```

يساعد ذلك على تقليل العمليات الحسابية غير الضرورية وضمان تعطيل Dropout أثناء التوليد.

---

# 9. Non-Functional Requirements | المتطلبات غير الوظيفية

## English

The system must satisfy several non-functional requirements to ensure reliability, maintainability, reproducibility, and security.

| Area | Requirement |
|---|---|
| Offline | Runs without external APIs. |
| Reproducibility | Fixed seeds and logged configuration. |
| Maintainability | Separate and modular components. |
| Reliability | Checkpointing and recovery support. |
| Performance | CUDA acceleration when available. |
| Observability | TensorBoard training metrics. |
| Data Integrity | Documented dataset sources and licenses. |
| Evaluation | Separate validation and test datasets. |
| Security | Never execute commands or files from training data. |

## العربية

يجب أن يحقق النظام مجموعة من المتطلبات غير الوظيفية لضمان الموثوقية وسهولة الصيانة وإمكانية إعادة التجارب والأمان.

| المجال | المتطلب |
|---|---|
| Offline | التشغيل دون الحاجة إلى External APIs. |
| Reproducibility | تثبيت Seeds وتسجيل إعدادات التجارب. |
| Maintainability | تقسيم النظام إلى مكونات مستقلة ومنظمة. |
| Reliability | دعم Checkpointing واستعادة التدريب. |
| Performance | استخدام CUDA عند توفرها. |
| Observability | تسجيل Training Metrics باستخدام TensorBoard. |
| Data Integrity | توثيق مصادر البيانات والتراخيص. |
| Evaluation | الفصل بين Validation وTest Datasets. |
| Security | عدم تنفيذ أوامر أو ملفات مأخوذة من بيانات التدريب. |

---

# 10. Pre-Training Validation Checklist | قائمة التحقق قبل التدريب

## English

Before starting full-scale training, the implementation must pass a series of validation tests.

These tests verify the correctness of the tokenizer, tensor operations, attention mechanism, gradient calculations, checkpoint handling, and generation pipeline.

All tests must pass before committing to long training runs.

1. **Tokenizer Round-Trip:** Verify that text can be encoded and decoded correctly.
2. **Input Shape Validation:** Confirm that input tensors match the expected dimensions.
3. **Attention Mask Correctness:** Verify that future positions are properly blocked.
4. **Future-Token Leakage Test:** Confirm that changing future tokens does not affect earlier position outputs.
5. **Forward Pass:** Ensure that the model produces valid outputs without runtime errors.
6. **Backward Pass:** Verify that gradients are calculated correctly.
7. **Gradient Finite-Value Test:** Confirm that gradients contain no NaN or infinite values.
8. **Parameter Count Verification:** Compare the actual model parameter count with the estimated value.
9. **Save/Load Checkpoint Equivalence:** Verify that model outputs remain consistent after saving and reloading a checkpoint.
10. **Greedy Generation Smoke Test:** Confirm that the generation pipeline can produce a short sequence using greedy decoding.

Long-term training must not begin until all ten tests pass successfully.

Early detection of implementation errors significantly reduces debugging time and prevents expensive training failures.

## العربية

قبل بدء التدريب الكامل، يجب أن يجتاز التنفيذ مجموعة من اختبارات التحقق.

تهدف هذه الاختبارات إلى التأكد من صحة Tokenizer وعمليات Tensors وآلية Attention وحساب Gradients وإدارة Checkpoints وعمل Generation Pipeline.

يجب اجتياز جميع الاختبارات قبل بدء عمليات التدريب طويلة المدى.

1. **Tokenizer Round-Trip:** التحقق من إمكانية تحويل النص إلى Tokens ثم إعادته إلى نص بشكل صحيح.
2. **Input Shape Validation:** التأكد من توافق أبعاد Input Tensors مع الأبعاد المتوقعة.
3. **Attention Mask Correctness:** التحقق من حجب المواقع المستقبلية بشكل صحيح.
4. **Future-Token Leakage Test:** التأكد من أن تغيير Tokens المستقبلية لا يؤثر على مخرجات المواقع السابقة.
5. **Forward Pass:** التأكد من أن النموذج ينتج مخرجات صحيحة دون Runtime Errors.
6. **Backward Pass:** التحقق من حساب Gradients بشكل صحيح.
7. **Gradient Finite-Value Test:** التأكد من عدم وجود NaN أو Infinity داخل Gradients.
8. **Parameter Count Verification:** مقارنة العدد الفعلي للـ Parameters مع العدد التقديري.
9. **Save/Load Checkpoint Equivalence:** التأكد من ثبات مخرجات النموذج بعد حفظ Checkpoint وإعادة تحميله.
10. **Greedy Generation Smoke Test:** التحقق من قدرة Generation Pipeline على إنتاج تسلسل قصير باستخدام Greedy Decoding.

يجب عدم بدء التدريب طويل المدى قبل اجتياز الاختبارات العشرة بنجاح.

يساعد اكتشاف أخطاء التنفيذ في مرحلة مبكرة على تقليل وقت Debugging وتجنب خسارة موارد التدريب.

---

# Conclusion | الخلاصة

## English

Mini Arabic GPT is designed as a modular, lightweight Arabic language modeling system based on a decoder-only Transformer.

Its architecture covers the complete language modeling pipeline, from Arabic text preprocessing and custom tokenization to model training, evaluation, autoregressive generation, and local deployment.

The implementation is structured around independent components, allowing each subsystem to be developed, tested, and improved separately.

The primary development objective is to produce a functional Arabic language model while maintaining clear control over its architecture, training process, and inference behavior.

## العربية

تم تصميم Mini Arabic GPT كنظام لغوي عربي خفيف ومعياري، يعتمد على معمارية Decoder-only Transformer.

تغطي المعمارية دورة العمل الكاملة للنمذجة اللغوية، بدءاً من معالجة النصوص العربية وإنشاء Tokenizer مخصص، وصولاً إلى تدريب النموذج وتقييمه وتوليد النصوص ونشره محلياً.

تم تنظيم التنفيذ باستخدام مكونات مستقلة، مما يسمح بتطوير كل نظام فرعي واختباره وتحسينه بشكل منفصل.

يتمثل الهدف الأساسي للمشروع في بناء نموذج لغوي عربي يعمل بشكل فعلي، مع الحفاظ على التحكم الكامل في معمارية النموذج وعملية التدريب وسلوك Inference.