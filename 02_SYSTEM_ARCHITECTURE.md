# My Mini Arabic GPT — How the System Fits Together
# معمارية Mini Arabic GPT — كيف أربط أجزاء نظامي

> A note to myself: this is the blueprint. When I'm lost in the code, I come back here to remember what I'm building and why.
>
> ملاحظة لنفسي: هذه هي المخطط الهندسي. عندما أضيع بين الأكواد أعود إلى هنا لأتذكر ما الذي أبنيه ولماذا.

---

## 1. The Big Picture | نظرة عامة

**English**

My system is a decoder-only Transformer, and I'm building every layer of it myself in PyTorch.

It's made of six subsystems:

1. Arabic Corpus Management
2. Custom BPE Tokenizer
3. Transformer Language Model
4. Training Engine
5. Evaluation & Generation Engine
6. Local Application Interface

**العربية**

نظامي يعتمد على معمارية Decoder-only Transformer، وسأبني جميع طبقات النموذج بنفسي باستخدام PyTorch.

يتكوّن النظام من ستة أنظمة فرعية:

1. Arabic Corpus Management
2. Custom BPE Tokenizer
3. Transformer Language Model
4. Training Engine
5. Evaluation & Generation Engine
6. Local Application Interface

### High-Level Architecture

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

## 2. My Model Configuration | إعدادات نموذجي

**English:** This is the baseline I'm starting with. I can change it later, but I'll write down every change.

**العربية:** هذا هو الإعداد الأساسي الذي سأبدأ به. أستطيع تغييره لاحقاً، لكنني سأدوّن كل تغيير.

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
| Bias | False in the main Linear layers / False في Linear Layers الرئيسية |
| LM Head | Untied |
| Weight Initialization | Random |

### Why Embedding Dimension = 320? | لماذا أختار 320؟

**English:** With 320 and 4 heads, each head gets a clean size:

```text
Head Dimension = 320 / 4 = 80
```

This puts my model inside the size range I'm aiming for, even with an LM Head that isn't tied to the token embeddings.

**العربية:** مع 320 و4 Heads يحصل كل Head على حجم نظيف:

```text
Head Dimension = 320 / 4 = 80
```

وهذا يجعل نموذجي ضمن نطاق الحجم الذي أستهدفه، حتى مع LM Head غير مرتبط بأوزان Token Embeddings.

### Parameter Count | عدد المعاملات

**English:** Here's my rough calculation, step by step.

**العربية:** هذا حسابي التقريبي خطوة بخطوة.

#### Token Embeddings

```text
8192 × 320 = 2,621,440
```

#### Positional Embeddings

```text
256 × 320 = 81,920
```

#### One Transformer Block | Block واحد

Attention:

```text
QKV Projection = 3 × 320 × 320
Output Projection = 320 × 320

Total = 409,600
```

Feed Forward:

```text
320 × 1280 + 1280 × 320

Total = 819,200
```

LayerNorm parameters:

```text
Approximately 1,280
```

Total for one block, roughly / إجمالي Block واحد تقريباً:

```text
1,230,080
```

Four blocks / أربعة Blocks:

```text
4 × 1,230,080 = 4,920,320
```

#### LM Head

```text
320 × 8192 = 2,621,440
```

#### Approximate Total | الإجمالي التقريبي

```text
Token Embeddings       2,621,440
Position Embeddings       81,920
Transformer Blocks     4,920,320
Final LayerNorm              640
LM Head               2,621,440
--------------------------------
Total                 10,245,760
```

**English:** The final number will shift a little depending on implementation details, biases, and any layers I add. I won't trust my hand calculation. I'll verify it in code:

**العربية:** سيتغير الرقم النهائي قليلاً حسب تفاصيل التنفيذ والـBias والطبقات التي أضيفها. لن أثق بحسابي اليدوي، بل سأتحقق منه بالكود:

```python
sum(p.numel() for p in model.parameters())
```

---

## 3. The Transformer Pieces | مكونات الـ Transformer

### 3.1 Token Embeddings

**English:** Every token ID becomes a numeric vector of length D.

**العربية:** كل Token ID يتحول إلى متجه عددي بطول D.

Input / المدخل:

```text
input_ids: [B, T]
```

Output / المخرج:

```text
token_embeddings: [B, T, D]
```

Where / حيث:

- B: Batch Size
- T: Sequence Length
- D: Embedding Dimension

Specs / المواصفات:

```text
Vocabulary = 8192
Embedding Dimension = 320
```

### 3.2 Positional Embeddings

**English:** A Transformer has no built-in sense of order the way an RNN does, so I have to give it position information myself. I'll use learned absolute positional embeddings.

**العربية:** الـ Transformer لا يمتلك إحساساً داخلياً بالترتيب مثل RNN، لذلك يجب أن أعطيه معلومات الموقع بنفسي. سأستخدم Learned Absolute Positional Embeddings.

```text
position_ids: [T]
position_embeddings: [T, D]
```

Then / ثم:

```text
x = token_embeddings + position_embeddings
```

Result / الناتج:

```text
[B, T, D]
```

**Reminder to myself:** reject any sequence longer than the Context Length, in both training and generation.

**تذكير لنفسي:** أمنع أي Sequence أطول من Context Length، في التدريب وفي التوليد.

### 3.3 Pre-LayerNorm

**English:** I'm choosing Pre-LN over Post-LN. My reasons:

- It's usually more stable when training a Transformer from random initialization.
- It improves gradient flow.
- It keeps normalization separate from the residual branch.

The structure:

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

**العربية:** أختار Pre-LN بدلاً من Post-LN. أسبابي:

- غالباً أكثر استقراراً عند تدريب Transformer من تهيئة عشوائية.
- يحسّن سلوك Gradient Flow.
- يفصل التطبيع عن الـ Residual Branch.

البنية موضحة في الكود أعلاه.

### 3.4 Causal Self-Attention

**English:** The point is to let each token look at itself and the tokens before it, and nothing after. Let me walk through the shapes with a concrete example so I don't get confused later:

```text
B = 4
T = 256
D = 320
H = 4
Head Dim = 80
```

**العربية:** الفكرة أن يرى كل Token نفسه والتوكنات السابقة فقط، ولا شيء بعده. سأمرّ على الأبعاد بمثال محدد حتى لا أرتبك لاحقاً:

QKV Projection:

```text
Input: [4, 256, 320]

QKV: [4, 256, 960]
```

After splitting / بعد الفصل:

```text
Q: [4, 256, 320]
K: [4, 256, 320]
V: [4, 256, 320]
```

After splitting into heads and reordering dimensions / بعد تقسيم Heads وإعادة ترتيب الأبعاد:

```text
Q: [4, 4, 256, 80]
K: [4, 4, 256, 80]
V: [4, 4, 256, 80]
```

Attention scores / حساب Attention Scores:

```text
Q × K^T
```

Result / الناتج:

```text
[4, 4, 256, 256]
```

Scaling:

```text
Attention Scores / sqrt(80)
```

Then I apply the causal mask. It only lets me look backward:

ثم أطبّق Causal Mask. هو يسمح لي بالنظر إلى الماضي فقط:

```text
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

**English:** 1 means allowed, 0 means blocked.

**العربية:** 1 تعني مسموح و0 تعني محجوب.

After Softmax / بعد Softmax:

```text
Attention Weights: [4, 4, 256, 256]
```

Then / ثم:

```text
Attention Output: [4, 4, 256, 80]
```

Merge the heads / دمج Heads:

```text
[4, 256, 320]
```

Output Projection:

```text
[4, 256, 320]
```

### 3.5 Feed Forward Network

**English:** Two Linear layers with a GELU in between:

```text
D = 320
FFN = 1280
```

**العربية:** طبقتان Linear بينهما GELU:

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

### 3.6 Residual Connections

**English:** Inside every Transformer block, with Pre-LayerNorm applied before each sub-layer:

**العربية:** داخل كل Transformer Block، مع تطبيق Pre-LayerNorm قبل كل Sub-layer:

```text
x = x + attention_output
x = x + ffn_output
```

### 3.7 Final LayerNorm

**English:** After the last Transformer block:

**العربية:** بعد آخر Transformer Block:

```text
x = LayerNorm(x)
```

Shape / الشكل:

```text
[B, T, 320]
```

### 3.8 Language Modeling Head

**English:** This turns each position's representation into a score for every token in my vocabulary.

**العربية:** هذا يحوّل تمثيل كل موقع إلى درجة لكل Token في القاموس.

```text
Linear(320, 8192)
```

Output / المخرج:

```text
Logits: [B, T, 8192]
```

**English:** I don't put a Softmax inside the model during training. CrossEntropyLoss works on logits directly.

**العربية:** لن أضع Softmax داخل النموذج أثناء التدريب؛ CrossEntropyLoss تتعامل مع Logits مباشرة.

---

## 4. Data & Tensor Flow | تدفق البيانات والـ Tensors

### Example Input | مثال على المدخل

```text
اللغة العربية جميلة
```

After tokenization / بعد Tokenization:

```text
[125, 872, 19, 442, 71]
```

**English:** These numbers are just for illustration. They're not real IDs until I train my tokenizer.

**العربية:** هذه الأرقام توضيحية فقط، وليست معرفات حقيقية قبل أن أدرّب الـ Tokenizer.

### Tensor Flow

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

### Data Flow Diagram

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

## 5. What the Model Is Learning | ما الذي يتعلمه النموذج

**English:** The task is causal language modeling. If my sequence is:

**العربية:** المهمة هي Causal Language Modeling. إذا كان تسلسلي:

```text
x = [A, B, C, D, E]
```

Then the inputs and targets are / فالمدخلات والأهداف:

```text
Input  = [A, B, C, D]
Target = [B, C, D, E]
```

**English:** The model learns:

**العربية:** النموذج يتعلم:

```text
P(B | A)
P(C | A, B)
P(D | A, B, C)
P(E | A, B, C, D)
```

### Cross Entropy Loss

```text
Loss = CrossEntropy(Logits, Targets)
```

**English:** If a batch ever contains padding, I'll exclude PAD from the loss. But in my baseline design I'm using fixed-length blocks, so I won't need PAD in every batch.

**العربية:** إذا احتوى Batch على Padding فسأستبعد PAD من الـ Loss. لكن في تصميمي الأساسي أستخدم Fixed-Length Blocks، فلن أحتاج إلى PAD في كل Batch.

---

## 6. My Training Engine | محرك التدريب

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

### Optimizer

**English:** AdamW. These are my starting settings:

**العربية:** AdamW. هذه إعداداتي الابتدائية:

| Parameter | Value |
|---|---:|
| Learning Rate | 3e-4 |
| Betas | (0.9, 0.95) |
| Weight Decay | 0.1 |
| Gradient Clip | 1.0 |
| Warmup | 5% of total steps / 5% من إجمالي Steps |
| Scheduler | Cosine Decay |

**Rule for myself:** test the learning rate on a small training set before I start the full run.

**قاعدة لنفسي:** أختبر Learning Rate على مجموعة تدريب صغيرة قبل أن أبدأ التدريب الكامل.

---

## 7. My Generation Engine | محرك التوليد

**English:** The engine takes a prompt and turns it into tokens. Then it:

1. Passes the context to the model.
2. Takes the logits for the last token.
3. Divides the logits by the temperature.
4. Applies top-k filtering.
5. Computes sampling probabilities.
6. Picks a new token.
7. Adds it to the context.
8. Repeats until EOS or the maximum length.

**العربية:** يستقبل المحرك الـ Prompt ويحوّله إلى Tokens. ثم:

1. يمرر Context إلى النموذج.
2. يستخرج Logits لآخر Token.
3. يقسم Logits على Temperature.
4. يطبق Top-k Filtering.
5. يحسب احتمالات الاختيار.
6. يختار Token جديداً.
7. يضيفه إلى Context.
8. يكرر العملية حتى EOS أو بلوغ الحد الأقصى.

### Temperature

```text
logits = logits / temperature
```

| Temperature | Behavior / السلوك |
|---|---|
| 0.3 | Conservative / توليد محافظ |
| 0.7 | Balanced / توازن |
| 1.0 | Original distribution / التوزيع الأصلي |
| 1.2 | More variety / تنوع أعلى |

### Top-k

**English:** Keep only the top K logits and block the rest. My experimental setting:

**العربية:** أحتفظ بأعلى K قيم من Logits وأحجب البقية. إعدادي التجريبي:

```text
Top-k = 40
```

**Reminder to myself:** during normal generation, never let it pick unwanted special tokens like PAD or BOS.

**تذكير لنفسي:** أثناء التوليد العادي لا أسمح باختيار رموز خاصة غير مرغوبة مثل PAD أو BOS.

### Context Management

**English:** When the sequence goes past the context length:

**العربية:** عندما يتجاوز التسلسل Context Length:

```text
context = context[-256:]
```

**English:** I must keep the tokens in order and never let any future information in.

**العربية:** يجب أن أحافظ على ترتيب الرموز وألا أُدخل أي معلومات من المستقبل.

---

## 8. My Streamlit App | تطبيق Streamlit

**English:** A simple local interface with:

- Text prompt input
- Generate button
- Temperature slider
- Top-k selector
- Maximum new tokens
- Generated text display
- Model information
- Checkpoint selection

**العربية:** واجهة محلية بسيطة تحتوي على:

- Text Prompt Input
- Generate Button
- Temperature Slider
- Top-k Selector
- Maximum New Tokens
- Generated Text Display
- Model Information
- Checkpoint Selection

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

To run it / التشغيل:

```bash
streamlit run app/app.py
```

**Reminder to myself:** load the model only once with a proper cache, and run it in `eval()` mode with `torch.inference_mode()`.

**تذكير لنفسي:** أحمّل النموذج مرة واحدة فقط باستخدام Cache مناسب، وأشغّله في وضع `eval()` مع `torch.inference_mode()`.

---

## 9. What the System Must Guarantee | المتطلبات غير الوظيفية

| Area / المجال | Requirement / المتطلب |
|---|---|
| Offline | Runs with no external API / التشغيل دون API خارجي |
| Reproducibility | Fixed seeds and logged config / تثبيت Seeds وتسجيل Config |
| Maintainability | Separate modules / فصل الوحدات |
| Reliability | Checkpointing |
| Performance | Use CUDA / استخدام CUDA |
| Observability | TensorBoard logging |
| Data Integrity | Document sources and licenses / توثيق المصادر والتراخيص |
| Evaluation | Keep validation separate from test / فصل Validation عن Test |
| Security | Never execute commands or files from training data / عدم تنفيذ أوامر أو ملفات من بيانات التدريب |

---

## 10. My Pre-Training Checklist | اختبارات القبول قبل التدريب

**English:** Before I start the full training run, all of these have to pass:

1. Tokenizer round-trip
2. Input shape validation
3. Attention mask correctness
4. Future-token leakage test
5. Forward pass
6. Backward pass
7. Gradient finite-value test
8. Parameter count verification
9. Save/load checkpoint equivalence
10. Greedy generation smoke test

I don't start long-term training until every single one passes. A bug found now costs minutes. A bug found after days of training costs days.

**العربية:** قبل أن أبدأ التدريب الكامل يجب أن تنجح كل هذه الاختبارات:

1. Tokenizer round-trip
2. Input shape validation
3. Attention mask correctness
4. Future-token leakage test
5. Forward pass
6. Backward pass
7. Gradient finite-value test
8. Parameter count verification
9. Save/load checkpoint equivalence
10. Greedy generation smoke test

لن أبدأ التدريب طويل المدى قبل نجاحها كلها. خطأ أكتشفه الآن يكلفني دقائق، وخطأ أكتشفه بعد أيام من التدريب يكلفني أياماً.
