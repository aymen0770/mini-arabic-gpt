# Mini Arabic GPT — Architecture Decision Records (ADRs)
# سجل القرارات المعمارية لنظام Mini Arabic GPT

## Document Purpose | الغرض من الوثيقة

This document records the major architectural decisions governing Mini Arabic GPT, including the context behind each decision, the selected approach, considered alternatives, technical rationale, consequences, and validation criteria.

تعرض هذه الوثيقة القرارات المعمارية الرئيسية التي تحكم تصميم Mini Arabic GPT، بما يشمل سياق كل قرار، والنهج المعتمد، والبدائل المدروسة، والمبررات التقنية، والنتائج المترتبة، ومعايير التحقق.

The Architecture Decision Records (ADR) format provides a consistent mechanism for documenting design choices and evaluating proposed changes. Previously accepted decisions should only be revised when supported by technical evidence, measurements, or clearly identified project requirements.

يوفر أسلوب Architecture Decision Records (ADR) آلية موحدة لتوثيق الاختيارات التصميمية وتقييم التغييرات المقترحة. ولا ينبغي تعديل القرارات المعتمدة إلا استناداً إلى أدلة تقنية أو قياسات فعلية أو متطلبات واضحة للمشروع.

Each ADR contains the following elements:

يتضمن كل ADR العناصر التالية:

- **Context:** The problem, requirement, or technical constraint.
  **السياق:** المشكلة أو المتطلب أو القيد التقني.

- **Decision:** The selected architectural approach.
  **القرار:** النهج المعماري المعتمد.

- **Alternatives:** Other approaches considered.
  **البدائل:** الخيارات الأخرى التي تمت دراستها.

- **Rationale:** The technical reasons supporting the decision.
  **المبررات:** الأسباب التقنية الداعمة للقرار.

- **Consequences:** The expected benefits and trade-offs.
  **النتائج:** الفوائد والمفاضلات المتوقعة.

- **Validation:** The tests and measurements used to evaluate the decision.
  **التحقق:** الاختبارات والقياسات المستخدمة لتقييم القرار.

---

# ADR-001: Build the BPE Tokenizer from Scratch
# بناء BPE Tokenizer من الصفر

**Status:** Accepted

## Context | السياق

The model requires a tokenizer to convert Arabic text into token IDs. Existing libraries such as SentencePiece and Hugging Face Tokenizers provide mature implementations, but they abstract away several internal operations involved in tokenizer construction and training.

The project requires direct implementation and understanding of the tokenizer internals rather than relying entirely on a ready-made solution.

يحتاج النموذج إلى Tokenizer لتحويل النصوص العربية إلى Token IDs. وتوفر المكتبات الموجودة، مثل SentencePiece وHugging Face Tokenizers، تطبيقات ناضجة، لكنها تخفي عدداً من العمليات الداخلية المرتبطة ببناء أداة التجزئة وتدريبها.

يتطلب المشروع تنفيذ وفهم المكونات الداخلية للـ Tokenizer بدلاً من الاعتماد الكامل على حل جاهز.

## Decision | القرار

A custom BPE tokenizer will be implemented in Python.

سيتم تنفيذ BPE Tokenizer مخصص باستخدام Python.

Its components include:

تتضمن مكوناته:

1. Unicode-aware text normalization.
2. Initial vocabulary construction.
3. Pair frequency counting.
4. Pair merging.
5. Vocabulary management.
6. Encoding.
7. Decoding.
8. Artifact serialization.

**Target vocabulary size | حجم المفردات المستهدف**

```text
Vocabulary Size = 8192
```

**Special tokens | الرموز الخاصة**

```text
PAD = 0
UNK = 1
BOS = 2
EOS = 3
```

These IDs are reserved before tokenizer training and remain fixed throughout the corresponding experiment.

يتم حجز هذه المعرّفات قبل تدريب Tokenizer، وتبقى ثابتة طوال التجربة المرتبطة بها.

## Alternatives | البدائل

### Alternative A: SentencePiece

**Advantages | المميزات**

- Mature implementation / تنفيذ ناضج.
- Good performance / أداء جيد.
- Subword tokenization support / دعم Subword Tokenization.
- Easy to use / سهولة الاستخدام.

**Disadvantages | العيوب**

- Does not fully support the objective of implementing BPE and understanding its internal operations.
  لا يحقق بالكامل هدف تنفيذ BPE وفهم عملياته الداخلية.

- Some training operations are abstracted by the library.
  بعض عمليات التدريب مخفية خلف واجهة المكتبة.

### Alternative B: Hugging Face Tokenizers

**Advantages | المميزات**

- High performance / أداء مرتفع.
- Support for multiple tokenization algorithms / دعم خوارزميات تجزئة متعددة.
- Convenient vocabulary serialization and loading / سهولة حفظ واسترجاع Vocabulary.

**Disadvantages | العيوب**

- Reduces the educational value of implementing tokenizer internals.
  يقلل الجانب التعليمي المتعلق بتنفيذ المكونات الداخلية.

- Introduces a dependency on an external tokenizer implementation.
  يضيف اعتماداً على تنفيذ خارجي للـ Tokenizer.

### Alternative C: Character-Level Tokenization

**Advantages | المميزات**

- Simple implementation / تنفيذ بسيط.
- No BPE training required / لا يحتاج إلى تدريب BPE.
- Direct character representation / تمثيل مباشر للمحارف.

**Disadvantages | العيوب**

- Longer token sequences / تسلسلات Token أطول.
- Higher attention computation cost / تكلفة حسابية أعلى لـ Attention.
- More training steps may be required to learn words and structures.
  قد يتطلب عدداً أكبر من خطوات التدريب لتعلم الكلمات والتراكيب.

## Rationale | المبررات

BPE provides a practical balance between:

توفر BPE توازناً عملياً بين:

- Sequence length / طول التسلسل.
- Vocabulary efficiency / كفاءة Vocabulary.
- Handling unseen words / التعامل مع الكلمات الجديدة.
- Representing recurring morphological units / تمثيل الوحدات الصرفية المتكررة.

A custom implementation also supports the project's educational and research objectives by exposing the internal vocabulary construction and merging process.

كما يدعم التنفيذ المخصص الأهداف التعليمية والبحثية للمشروع من خلال إظهار آلية بناء Vocabulary وعمليات الدمج الداخلية.

## Consequences | النتائج

**Advantages | الإيجابيات**

- A project-specific vocabulary.
  Vocabulary مخصصة للمشروع.

- Full control over normalization.
  تحكم كامل في Normalization.

- Direct understanding of token construction.
  فهم مباشر لآلية بناء Tokens.

- A foundation for future Arabic-specific tokenizer improvements.
  أساس لتطوير Tokenizer أكثر تخصصاً باللغة العربية مستقبلاً.

**Trade-offs | السلبيات**

- Additional development and testing time.
  وقت إضافي للتطوير والاختبار.

- Potential bugs in merge rules.
  احتمالية وجود أخطاء في Merge Rules.

- Lower performance compared with optimized libraries.
  أداء أقل مقارنة بالمكتبات المحسّنة.

- Additional responsibility for Unicode correctness.
  مسؤولية إضافية لضمان صحة معالجة Unicode.

## Validation | التحقق

The implementation must pass:

يجب أن يجتاز التنفيذ الاختبارات التالية:

- Round-trip tests.
- Vocabulary consistency tests.
- Unknown token tests.
- Arabic Unicode tests.
- Compression ratio evaluation.
- Encoding and decoding benchmarks.

---

# ADR-002: Implement the Transformer with torch.nn.Module
# تنفيذ Transformer باستخدام torch.nn.Module

**Status:** Accepted

## Context | السياق

The project requires a decoder-only Transformer implemented from scratch.

Ready-made GPT and Transformer libraries provide complete architectures, but their use would abstract several operations that need to remain visible and independently testable:

يتطلب المشروع بناء Decoder-only Transformer من الصفر.

توفر مكتبات GPT وTransformer الجاهزة معماريات متكاملة، لكن استخدامها سيخفي عدداً من العمليات التي يجب أن تبقى واضحة وقابلة للاختبار المستقل:

- Attention computation.
- Causal masking.
- Residual connections.
- Layer normalization.
- Feed-forward networks.
- Logits generation.

## Decision | القرار

All model layers will be implemented using:

سيتم تنفيذ جميع طبقات النموذج باستخدام:

```text
torch.nn.Module
```

**Model components | مكونات النموذج**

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

PyTorch Autograd and fundamental tensor operations will be used for training and gradient computation. Ready-made model libraries will not be used to construct the architecture or load pretrained weights.

سيتم استخدام PyTorch Autograd وعمليات Tensor الأساسية للتدريب وحساب Gradients. ولن يتم استخدام مكتبات النماذج الجاهزة لبناء المعمارية أو تحميل Pretrained Weights.

## Alternatives | البدائل

### Alternative A: Hugging Face Transformers

**Advantages | المميزات**

- Mature library / مكتبة ناضجة.
- Ready-made models / نماذج جاهزة.
- Training and evaluation utilities / أدوات التدريب والتقييم.
- Convenient checkpoint management / سهولة إدارة Checkpoints.

**Disadvantages | العيوب**

- Abstracts implementation details.
  يخفي تفاصيل التنفيذ.

- Does not fully support the project's learning objectives.
  لا يحقق بالكامل الأهداف التعليمية للمشروع.

- Reduces visibility into the custom GPT architecture.
  يقلل وضوح تفاصيل معمارية GPT المخصصة.

### Alternative B: Implementing the Mathematics with NumPy

**Advantages | المميزات**

- Low-level understanding / فهم منخفض المستوى.
- Direct control over computations / تحكم مباشر في العمليات الحسابية.

**Disadvantages | العيوب**

- Limited direct GPU support.
  محدودية الدعم المباشر لـ GPU.

- No built-in automatic differentiation.
  غياب Automatic Differentiation المدمج.

- More difficult implementation of an efficient training engine.
  صعوبة أكبر في بناء Training Engine فعال.

### Alternative C: PyTorch Functional API

Example operations:

أمثلة على العمليات:

```text
torch.matmul
torch.softmax
torch.nn.functional
```

**Advantages | المميزات**

- Direct control over computations.
  تحكم مباشر في العمليات الحسابية.

- High implementation flexibility.
  مرونة كبيرة في التنفيذ.

- Suitable for custom attention implementations.
  مناسب لتنفيذ Attention مخصص.

**Disadvantages | العيوب**

- Requires careful code organization.
  يحتاج إلى تنظيم دقيق للكود.

- Can reduce code clarity without proper modularization.
  قد يقلل وضوح الكود في حال غياب التقسيم المناسب إلى وحدات.

## Rationale | المبررات

Using `torch.nn.Module` with fundamental PyTorch operations provides a suitable balance between:

يوفر استخدام `torch.nn.Module` مع عمليات PyTorch الأساسية توازناً مناسباً بين:

- Architectural clarity / الوضوح المعماري.
- Ease of testing / سهولة الاختبار.
- Parameter management / إدارة Parameters.
- Backpropagation / تنفيذ Backpropagation.
- CUDA support / دعم CUDA.

## Consequences | النتائج

**Advantages | الإيجابيات**

- Direct understanding of the model architecture.
  فهم مباشر لمعمارية النموذج.

- Full control over individual layers.
  تحكم كامل في الطبقات الفردية.

- Easier tensor shape validation.
  سهولة التحقق من Tensor Shapes.

- Easier parameter counting.
  سهولة حساب Parameter Count.

**Trade-offs | السلبيات**

- Causal masking must be implemented correctly.
  يجب تنفيذ Causal Masking بصورة صحيحة.

- Tensor shape errors require explicit testing.
  تتطلب أخطاء Tensor Shapes اختبارات واضحة.

- Gradient and numerical stability tests are necessary.
  ضرورة تنفيذ اختبارات Gradient وNumerical Stability.

- Development time is longer.
  وقت التطوير أطول.

## Validation | التحقق

1. Forward pass.
2. Backward pass.
3. Causal mask tests.
4. Gradient tests.
5. Parameter count verification.
6. Save/load equivalence.
7. Comparison of custom attention with a simple reference implementation on small inputs.

---

# ADR-003: Select a Model Size of 8–15M Parameters
# اختيار حجم نموذج يتراوح بين 8 و15 مليون Parameter

**Status:** Accepted

## Context | السياق

The target environment is a local development machine with the following expected specifications:

تستهدف بيئة التطوير جهازاً محلياً بالمواصفات المتوقعة التالية:

- RAM: 16 GB.
- NVIDIA GPU: At least 8 GB VRAM according to advertised specifications.
- Python environment.
- Intermediate programming experience.

The model must be trainable locally without requiring a cloud GPU.

يجب أن يكون النموذج قابلاً للتدريب محلياً دون الحاجة إلى Cloud GPU.

## Decision | القرار

The baseline model configuration is:

تعتمد الإعدادات الأساسية للنموذج على:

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
| Parameters | Approximately 10.25M |

An untied LM head is used, meaning that the output projection weights are not shared with the token embedding weights.

يتم استخدام Untied LM Head، أي أن أوزان Output Projection غير مشتركة مع أوزان Token Embeddings.

## Alternatives | البدائل

### Alternative A: Smaller Model

```text
Layers = 2
Embedding = 128
Heads = 4
Context = 128
```

**Advantages | المميزات**

- Faster training / تدريب أسرع.
- Lower memory consumption / استهلاك أقل للذاكرة.
- Suitable for early implementation tests / مناسب للاختبارات الأولية.

**Disadvantages | العيوب**

- Lower representational capacity.
  قدرة تمثيلية أقل.

- Limited capacity to learn linguistic relationships.
  قدرة محدودة على تعلم العلاقات اللغوية.

- Less representative of a complete GPT architecture experiment.
  أقل ملاءمة لتجربة معمارية GPT متكاملة.

### Alternative B: Medium Model

```text
Layers = 4
Embedding = 320
Heads = 4
Context = 256
```

**Advantages | المميزات**

- Balance between model size and architectural complexity.
  توازن بين حجم النموذج والتعقيد المعماري.

- Suitable for studying attention.
  مناسب لدراسة Attention.

- Can be trained locally with appropriate batch size configuration.
  قابل للتدريب محلياً مع ضبط Batch Size بصورة مناسبة.

**Disadvantages | العيوب**

- Requires sufficient training data.
  يحتاج إلى بيانات تدريب كافية.

- Training may take considerable time.
  قد يستغرق التدريب وقتاً ملحوظاً.

- Requires careful memory management.
  يحتاج إلى إدارة دقيقة للذاكرة.

### Alternative C: Larger Model

```text
Layers = 12
Embedding = 768
Heads = 12
Context = 1024
```

**Advantages | المميزات**

- Greater representational capacity.
  قدرة تمثيلية أكبر.

- More capacity for learning linguistic relationships.
  سعة أكبر لتعلم العلاقات اللغوية.

**Disadvantages | العيوب**

- High memory consumption.
  استهلاك مرتفع للذاكرة.

- More expensive training.
  تكلفة تدريب أعلى.

- Significantly greater data requirements.
  احتياجات أكبر بكثير من البيانات.

- Incompatible with the project's initial time and compute budget.
  غير مناسب للميزانية الزمنية والحاسوبية الأولية للمشروع.

## Rationale | المبررات

The medium configuration supports the project's primary objectives:

تدعم الإعدادات المتوسطة الأهداف الرئيسية للمشروع:

- Building a complete Transformer architecture.
  بناء معمارية Transformer متكاملة.

- Experimenting with Multi-Head Attention.
  إجراء تجارب على Multi-Head Attention.

- Studying causal language modeling.
  دراسة Causal Language Modeling.

- Training the model locally.
  تدريب النموذج محلياً.

- Completing the initial system implementation within 30 days.
  إكمال التنفيذ الأولي للنظام خلال 30 يوماً.

## Consequences | النتائج

**Advantages | الإيجابيات**

- Suitable model size for local experiments.
  حجم مناسب للتجارب المحلية.

- Architecture is relatively easy to inspect.
  سهولة نسبية في فحص المعمارية.

- Hyperparameters can be adjusted experimentally.
  إمكانية تعديل Hyperparameters من خلال التجارب.

**Trade-offs | السلبيات**

- The model will not acquire linguistic knowledge comparable to large-scale models.
  لن يكتسب النموذج معرفة لغوية تضاهي النماذج الكبيرة.

- Generation quality depends heavily on data quality and training.
  تعتمد جودة التوليد بدرجة كبيرة على جودة البيانات والتدريب.

- GPU memory usage requires continuous monitoring.
  يتطلب استهلاك GPU Memory مراقبة مستمرة.

## Validation | التحقق

Before full training:

قبل بدء التدريب الكامل:

1. Calculate the exact parameter count.
2. Measure VRAM during the forward pass.
3. Measure VRAM during the backward pass.
4. Run a short training experiment.
5. Measure tokens per second.
6. Determine a suitable batch size.

The VRAM estimate must include more than model parameters. Activations, gradients, optimizer states, and temporary computation buffers must also be measured.

يجب ألا يعتمد تقدير VRAM على عدد Parameters وحده. بل يجب قياس Activations وGradients وOptimizer States وTemporary Computation Buffers أيضاً.

---

# ADR-004: Train from Scratch Instead of Fine-tuning
# التدريب من الصفر بدلاً من Fine-tuning

**Status:** Accepted

## Context | السياق

Two primary approaches are available for building an Arabic language model:

يتوفر نهجان رئيسيان لبناء نموذج لغوي عربي:

1. Starting from an existing Arabic model and fine-tuning it.
2. Creating a new architecture and training it from randomly initialized weights.

The project's primary objective is to build an independent model from scratch.

الهدف الأساسي للمشروع هو بناء نموذج مستقل من الصفر.

## Decision | القرار

The model will use random initialization.

سيستخدم النموذج Random Initialization.

The following components will start with randomly initialized weights:

ستبدأ المكونات التالية بأوزان مهيأة عشوائياً:

- Token embeddings.
- Position embeddings.
- Attention projections.
- Feed-forward layers.
- LM head.

No pretrained weights or ready-made model checkpoints will be used, including:

لن يتم استخدام Pretrained Weights أو Model Checkpoints جاهزة، بما في ذلك:

- AraBERT weights.
- MARBERT weights.
- Pretrained GPT weights.
- Any external pretrained model checkpoint.

## Alternatives | البدائل

### Alternative A: Fine-tuning AraBERT

**Advantages | المميزات**

- Prior Arabic language representations.
  تمثيلات لغوية عربية مسبقة.

- Strong classification performance.
  أداء جيد في مهام التصنيف.

- Usually requires less training data.
  يحتاج عادةً إلى بيانات تدريب أقل.

**Disadvantages | العيوب**

- AraBERT is an encoder architecture.
  AraBERT يعتمد على معمارية Encoder.

- It is not a traditional GPT-style autoregressive generator.
  ليس نموذج توليد Autoregressive من نمط GPT التقليدي.

- Does not satisfy the from-scratch requirement.
  لا يحقق شرط التدريب من الصفر.

### Alternative B: Fine-tuning MARBERT

**Advantages | المميزات**

- Designed for Arabic text and dialectal variations.
  مناسب للنصوص العربية واختلافاتها اللهجية.

- Strong representations for social-media Arabic.
  يوفر تمثيلات جيدة للعربية المستخدمة في وسائل التواصل الاجتماعي.

**Disadvantages | العيوب**

- Depends on pretrained weights.
  يعتمد على أوزان مدرّبة مسبقاً.

- Does not provide an independently trained language model.
  لا يوفر نموذجاً لغوياً مستقلاً من حيث التدريب.

- Retains constraints inherited from the original model.
  يحتفظ بالقيود المرتبطة بالنموذج الأصلي.

### Alternative C: Using a Ready-made GPT

**Advantages | المميزات**

- Usually stronger generation quality.
  جودة توليد أفضل عادةً.

- Faster development.
  تطوير أسرع.

- Stronger immediate practical results.
  نتائج عملية أقوى في البداية.

**Disadvantages | العيوب**

- Does not satisfy the core research objective.
  لا يحقق الهدف البحثي الأساسي.

- Abstracts fundamental training operations.
  يخفي العمليات الأساسية للتدريب.

- Does not support direct study of learning from random initialization.
  لا يتيح دراسة التعلم انطلاقاً من Random Initialization بصورة مباشرة.

## Rationale | المبررات

Training from scratch makes it possible to investigate:

يتيح التدريب من الصفر دراسة:

- How a Transformer learns language.
  كيفية تعلم Transformer للغة.

- How embeddings evolve during training.
  كيفية تطور Embeddings أثناء التدريب.

- How attention learns relationships between tokens.
  كيفية تعلم Attention للعلاقات بين Tokens.

- How the loss changes throughout training.
  كيفية تغير Loss خلال التدريب.

- The effect of dataset size on generation quality.
  تأثير حجم Dataset على جودة التوليد.

- The effect of vocabulary size on learning.
  تأثير Vocabulary Size على التعلم.

## Consequences | النتائج

**Advantages | الإيجابيات**

- An independently trained model.
  نموذج مدرّب بصورة مستقلة.

- Deeper understanding of the training process.
  فهم أعمق لعملية التدريب.

- Direct visibility into each learning stage.
  إمكانية دراسة كل مرحلة من مراحل التعلم.

- Checkpoints generated by the project's own training pipeline.
  Checkpoints ناتجة عن Training Pipeline الخاص بالمشروع.

**Trade-offs | السلبيات**

- Greater data requirements.
  احتياجات أكبر من البيانات.

- Longer training time.
  وقت تدريب أطول.

- Lower expected quality compared with established pretrained models.
  جودة متوقعة أقل مقارنة بالنماذج المدرّبة مسبقاً.

- More experiments may be required to achieve coherent Arabic generation.
  قد يتطلب الوصول إلى توليد عربي متماسك عدداً أكبر من التجارب.

## Validation | التحقق

The implementation must demonstrate that:

يجب أن يثبت التنفيذ أن:

1. All model parameters were initialized randomly.
2. No pretrained weights are present.
3. Training uses the project's own dataset.
4. Checkpoints originate from the project's training pipeline.
5. Validation loss improves relative to the initial training state.
6. The model can complete text not present in the training split.

---

# ADR-005: Adopt Pre-LayerNorm
# اعتماد Pre-LayerNorm

**Status:** Accepted

## Context | السياق

LayerNorm can be positioned before or after the attention and feed-forward sub-layers. This placement affects the architecture and gradient flow during training.

يمكن وضع LayerNorm قبل أو بعد Attention وFeed-Forward Sub-layers. ويؤثر هذا الاختيار في بنية النموذج وتدفق Gradients أثناء التدريب.

## Decision | القرار

The architecture adopts Pre-LayerNorm.

تعتمد المعمارية Pre-LayerNorm.

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

## Alternatives | البدائل

- Post-LayerNorm.
- Pre-LayerNorm.
- RMSNorm.

## Rationale | المبررات

Pre-LayerNorm is a suitable choice for a small decoder-only model trained from random initialization. It often provides more stable gradient flow in practical Transformer training configurations.

يُعد Pre-LayerNorm اختياراً مناسباً لنموذج Decoder-only صغير يتم تدريبه من تهيئة عشوائية. كما يوفر غالباً تدفقاً أكثر استقراراً لـ Gradients في إعدادات تدريب Transformer العملية.

## Consequences | النتائج

- A LayerNorm operation is required before each sub-layer.
  الحاجة إلى LayerNorm قبل كل Sub-layer.

- A final LayerNorm is required before the language modeling head.
  الحاجة إلى Final LayerNorm قبل Language Modeling Head.

- A small increase in parameter count.
  زيادة طفيفة في عدد Parameters.

---

# ADR-006: Use Learned Positional Embeddings
# استخدام Learned Positional Embeddings

**Status:** Accepted

## Context | السياق

The Transformer architecture does not inherently encode token order through its attention mechanism. Positional information must therefore be introduced into the input representations.

لا تتضمن معمارية Transformer تمثيلاً لترتيب Tokens بصورة تلقائية من خلال Attention، ولذلك يجب إدخال المعلومات الموضعية ضمن تمثيلات الإدخال.

## Decision | القرار

The model uses learned absolute positional embeddings with the following dimensions:

يستخدم النموذج Learned Absolute Positional Embeddings بالأبعاد التالية:

```text
[256, 320]
```

## Alternatives | البدائل

### Sinusoidal Positional Embeddings

- No trainable positional parameters.
  لا تتطلب Parameters موضعية قابلة للتدريب.

- Provide fixed positional representations.
  توفر تمثيلات موضعية ثابتة.

- Not required for the initial project configuration.
  ليست ضرورية للإعداد الأولي للمشروع.

### Rotary Positional Embeddings (RoPE)

- Suitable for many modern decoder-only architectures.
  مناسبة للعديد من معماريات Decoder-only الحديثة.

- Provide useful positional representation properties.
  توفر خصائص مفيدة لتمثيل المواقع.

- Require additional implementation and testing.
  تحتاج إلى تنفيذ واختبارات إضافية.

## Rationale | المبررات

Learned positional embeddings provide a simpler implementation and are suitable for an architecture with a fixed context length.

توفر Learned Positional Embeddings تنفيذاً أبسط، وتناسب معمارية تعتمد على Context Length ثابت.

## Consequences | النتائج

- The supported sequence length is limited to 256 positions unless the architecture and positional embeddings are modified.
  يقتصر طول التسلسل المدعوم على 256 موضعاً ما لم يتم تعديل المعمارية وPositional Embeddings.

- Positional embeddings must be learned during training.
  يجب تعلم Positional Embeddings أثناء التدريب.

- Context length changes require careful checkpoint compatibility handling.
  تتطلب تغييرات Context Length معالجة دقيقة لتوافق Checkpoints.

---

# ADR-007: Use AdamW with a Cosine Learning Rate Schedule
# استخدام AdamW مع Cosine Learning Rate Schedule

**Status:** Accepted

## Context | السياق

The training pipeline requires an optimizer and learning rate schedule suitable for stable Transformer training.

تحتاج Training Pipeline إلى Optimizer وLearning Rate Schedule مناسبين لتحقيق تدريب مستقر لـ Transformer.

## Decision | القرار

The initial optimizer configuration is:

تعتمد الإعدادات الأولية على:

```text
Optimizer: AdamW
Learning Rate: 3e-4
Betas: (0.9, 0.95)
Weight Decay: 0.1
Gradient Clipping: 1.0
Warmup: 5%
Scheduler: Cosine Decay
```

These values are starting configurations and must be evaluated experimentally. They are not guaranteed to be optimal for every dataset or training duration.

تمثل هذه القيم إعدادات ابتدائية تخضع للتقييم التجريبي، ولا تُعد قيماً مثالية مضمونة لجميع مجموعات البيانات أو مدد التدريب.

## Alternatives | البدائل

- SGD.
- Adam.
- RMSProp.
- Constant Learning Rate.
- Linear Decay.

## Rationale | المبررات

AdamW provides a suitable starting point for training a small Transformer and separates weight decay from Adam's adaptive update mechanism.

Warmup reduces the risk of excessively large parameter updates during early training, while cosine decay gradually reduces the learning rate as training progresses.

يوفر AdamW نقطة بداية مناسبة لتدريب Transformer صغير، كما يفصل Weight Decay عن آلية التحديث التكيفية الخاصة بـ Adam.

تقلل Warmup من احتمالية حدوث تحديثات كبيرة جداً للمعاملات في بداية التدريب، بينما تعمل Cosine Decay على خفض Learning Rate تدريجياً مع تقدم التدريب.

## Consequences | النتائج

- Learning rate values must be logged throughout training.
  يجب تسجيل Learning Rate طوال التدريب.

- Scheduler state must be included in checkpoints.
  يجب حفظ Scheduler State داخل Checkpoints.

- Total training steps must be defined before scheduling begins.
  يجب تحديد Total Training Steps قبل بدء الجدولة.

- Learning rate experiments are required to evaluate the initial values.
  يجب تنفيذ Learning Rate Experiments لتقييم القيم الأولية.

---

# ADR-008: Use Fixed-Length Training Windows
# استخدام Fixed-Length Training Windows

**Status:** Accepted

## Context | السياق

The training corpus must be converted into fixed-size sequences suitable for batching and efficient Transformer execution.

يجب تحويل Training Corpus إلى تسلسلات ثابتة الحجم لتناسب Batching وتنفيذ Transformer بكفاءة.

## Decision | القرار

The baseline uses a fixed context length of 256 and an initial stride equal to the context length.

تعتمد الإعدادات الأساسية على Context Length ثابت يساوي 256، مع Stride ابتدائي يساوي طول السياق.

```text
Sequence Length = 256
Stride = 256
```

## Alternatives | البدائل

- Variable-length batches.
- Overlapping sliding windows.
- Dynamic padding.

## Rationale | المبررات

Fixed-length windows simplify:

تعمل Fixed-Length Windows على تبسيط:

- Batching.
- Attention masking.
- GPU memory estimation.
- Training loop implementation.

## Consequences | النتائج

- Some contextual continuity between windows may be lost.
  قد يحدث فقدان لبعض الترابط السياقي بين النوافذ.

- Document boundaries must be preserved.
  يجب الحفاظ على حدود الوثائق.

- Windows must not cross train/validation boundaries.
  يجب ألا تتجاوز Windows حدود Train/Validation.

- Smaller strides can be evaluated in later experiments.
  يمكن تقييم Strides أصغر في التجارب اللاحقة.

---

# ADR-009: Support Mixed Precision and Gradient Accumulation
# دعم Mixed Precision وGradient Accumulation

**Status:** Accepted

## Context | السياق

The available GPU memory is limited compared with the requirements of larger language models. Training efficiency must therefore be improved without immediately increasing model size or hardware requirements.

تُعد GPU Memory المتاحة محدودة مقارنة بمتطلبات النماذج اللغوية الأكبر. لذلك يجب تحسين كفاءة التدريب دون زيادة حجم النموذج أو متطلبات Hardware بصورة مباشرة.

## Decision | القرار

The training engine supports mixed precision and gradient accumulation.

يدعم Training Engine كلاً من Mixed Precision وGradient Accumulation.

Precision selection depends on actual GPU capabilities:

يعتمد اختيار Precision على إمكانيات GPU الفعلية:

- BF16 when supported.
  استخدام BF16 عند توفر الدعم.

- FP16 with GradScaler when required.
  استخدام FP16 مع GradScaler عند الحاجة.

- FP32 as the reference configuration.
  استخدام FP32 كإعداد مرجعي للمقارنة.

## Alternatives | البدائل

- FP32-only training.
- Increasing the micro-batch size directly.
- Reducing the model size whenever memory becomes limited.

## Rationale | المبررات

Mixed precision can reduce memory consumption for selected operations and may improve training throughput.

Gradient accumulation increases the effective batch size without requiring a corresponding increase in micro-batch size.

يمكن أن يقلل Mixed Precision استهلاك الذاكرة لبعض العمليات، وقد يحسن سرعة التدريب.

أما Gradient Accumulation فيتيح زيادة Effective Batch Size دون الحاجة إلى زيادة Micro Batch Size بالمقدار نفسه.

## Consequences | النتائج

- Increased training loop complexity.
  زيادة تعقيد Training Loop.

- Correct GradScaler management is required for FP16.
  ضرورة إدارة GradScaler بصورة صحيحة عند استخدام FP16.

- Numerical stability must be tested.
  ضرورة اختبار Numerical Stability.

- Actual memory consumption must be measured rather than assuming a fixed reduction.
  يجب قياس استهلاك الذاكرة الفعلي بدلاً من افتراض نسبة توفير ثابتة.

---

# ADR-010: Separate Training and Generation
# فصل Training عن Generation

**Status:** Accepted

## Context | السياق

Training and generation use the same model architecture, but their execution lifecycles and operational requirements are different.

يستخدم Training وGeneration معمارية النموذج نفسها، لكن دورة تشغيل كل منهما ومتطلباته التشغيلية مختلفة.

Training updates model parameters, whereas generation performs inference using an already trained model.

يقوم Training بتحديث معاملات النموذج، بينما ينفذ Generation عمليات Inference باستخدام نموذج مدرّب مسبقاً.

## Decision | القرار

The Generation Engine is implemented independently of the Training Engine.

يتم تنفيذ Generation Engine بصورة مستقلة عن Training Engine.

**Execution Flow | مسار التنفيذ**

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

- Easier independent testing.
  سهولة الاختبار المستقل.

- Clear separation of responsibilities.
  فصل واضح للمسؤوليات.

- Prevents parameter updates during inference.
  منع تحديث Parameters أثناء Inference.

- Allows the model to run independently of the training pipeline.
  إمكانية تشغيل النموذج بصورة مستقلة عن Training Pipeline.

## Consequences | النتائج

- The generation process must load a trained checkpoint.
  يجب أن تقوم عملية التوليد بتحميل Checkpoint مدرّب.

- The tokenizer version and model configuration must match the checkpoint.
  يجب أن يتطابق إصدار Tokenizer وModel Configuration مع Checkpoint.

- The model must be switched to evaluation mode.
  يجب تحويل النموذج إلى eval mode.

- `torch.inference_mode()` is used to avoid constructing an unnecessary computation graph.
  يتم استخدام `torch.inference_mode()` لتجنب إنشاء Computation Graph غير ضروري.

---

# 2. Summary of Accepted Decisions
# ملخص القرارات المعمارية المعتمدة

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

# 3. Deferred Architectural Decisions
# القرارات المعمارية المؤجلة

The following enhancements are outside the scope of the initial version and will be reconsidered after the baseline implementation becomes stable.

تقع التحسينات التالية خارج نطاق النسخة الأولية، وسيتم إعادة تقييمها بعد استقرار التنفيذ الأساسي.

1. Rotary Positional Embeddings (RoPE).
2. RMSNorm.
3. Weight tying between token embeddings and the LM head.
4. Flash Attention.
5. Longer context length.
6. Additional Transformer layers.
7. A model specialized in Algerian Arabic dialects.
8. Fine-tuning experiments for comparison with the from-scratch model.
9. Distributed training.
10. Retrieval-Augmented Generation (RAG).

These features will not be introduced before the first version is stable. This constraint preserves experimental consistency and makes comparisons between baseline runs more reliable.

لن تتم إضافة هذه الميزات قبل استقرار النسخة الأولى. ويساعد هذا القيد في الحفاظ على اتساق التجارب وجعل المقارنة بين نتائج التشغيل الأساسية أكثر موثوقية.

---

# 4. Engineering Principles and Priorities
# المبادئ الهندسية والأولويات

## 4.1 Engineering Principle | المبدأ الهندسي

Every architectural addition or modification must be supported by measurements, experiments, or documented technical requirements. Increased architectural complexity must not be treated as evidence of improved performance.

يجب أن يستند كل تعديل أو إضافة معمارية إلى قياسات أو تجارب أو متطلبات تقنية موثقة. ولا ينبغي اعتبار زيادة التعقيد المعماري دليلاً بحد ذاتها على تحسن الأداء.

## 4.2 Engineering Priorities | الأولويات الهندسية

The project follows this priority order:

يعتمد المشروع ترتيب الأولويات التالي:

1. **Correctness** — صحة التنفيذ.
2. **Reproducibility** — إمكانية إعادة إنتاج النتائج.
3. **Data Quality** — جودة البيانات.
4. **Training Stability** — استقرار التدريب.
5. **Evaluation** — التقييم.
6. **Performance Optimization** — تحسين الأداء.
7. **Feature Expansion** — توسيع الميزات.

## 4.3 Final Objective | الهدف النهائي

### English

The objective is to develop a small, independently trained Arabic language model with a fully understood internal architecture, a reproducible local training pipeline, and a modular foundation for continued research and development.

### العربية

يتمثل الهدف في تطوير نموذج لغوي عربي صغير ومدرّب بصورة مستقلة، مع فهم كامل لمعمارية مكوناته الداخلية، وامتلاك Training Pipeline محلية قابلة لإعادة إنتاج النتائج، وبنية معيارية تسمح بمواصلة البحث والتطوير.