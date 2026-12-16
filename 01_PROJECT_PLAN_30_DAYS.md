# My Mini Arabic GPT — 30 Days, No Excuses
# خطتي لبناء Mini Arabic GPT خلال 30 يوماً

> A note to myself: this is my plan. I wrote it so I can open it on a bad day and know exactly what to do next.
>
> ملاحظة لنفسي: هذه خطتي أنا. كتبتها حتى أفتحها في يوم متعب وأعرف بالضبط ما الخطوة التالية.

---

## 1. What I'm Building | ما الذي سأبنيه

**English**

I'm going to build a small Arabic language model from scratch. I'll use PyTorch and a decoder-only Transformer, and I'll train every weight from random initialization. No pretrained models, no shortcuts. Whatever this model knows, it will know because I gave it the data and trained it myself.

I'll build every piece with my own hands:

- A custom BPE tokenizer
- An Arabic text data pipeline
- A decoder-only Transformer
- A next-token prediction training pipeline
- A text generation engine
- An evaluation framework
- A Streamlit interface

**العربية**

سأبني نموذجاً لغوياً عربياً صغيراً من الصفر. سأستخدم PyTorch ومعمارية Decoder-only Transformer، وسأدرّب كل الأوزان من تهيئة عشوائية (Random Initialization). لا نماذج جاهزة ولا اختصارات. أي شيء سيعرفه هذا النموذج سيعرفه لأنني أنا من جهّز البيانات ودرّبه.

سأبني كل جزء بنفسي:

- BPE Tokenizer مخصص
- Arabic Text Data Pipeline
- Decoder-only Transformer
- Next Token Prediction Training Pipeline
- Text Generation Engine
- Evaluation Framework
- واجهة Streamlit

### My Target Specs | المواصفات التي أستهدفها

| Property / الخاصية | Value / القيمة |
|---|---|
| Architecture | Decoder-only Transformer |
| Parameters | ~8–15M |
| Number of Layers | 4 |
| Attention Heads | 4 |
| Embedding Dimension | 256 or 320 / 256 أو 320 |
| Vocabulary Size | 8,192 |
| Context Length | 256 |
| Tokenizer | Custom BPE |
| Framework | PyTorch |
| Precision | FP16/BF16 (depending on my GPU / حسب دعم GPU عندي) |
| Optimizer | AdamW |
| Training Objective | Causal Language Modeling |

**Remember:** the final parameter count depends on my dimensions and vocabulary size. I won't guess it. I'll calculate it in code before I start training.

**أتذكّر:** عدد المعاملات النهائي يعتمد على الأبعاد وحجم القاموس. لن أخمّنه، بل سأحسبه بالكود قبل أن أبدأ التدريب.

---

## 2. My Day-by-Day Plan | جدولي اليومي

## Week 1: Data & Tokenizer
## الأسبوع الأول: البيانات والـ Tokenizer

**My goal:** a clean Arabic dataset and a tokenizer I can trust because I tested it.

**هدفي:** مجموعة بيانات عربية نظيفة وTokenizer أثق به لأنني اختبرته.

| Day / اليوم | What I do / ما سأفعله | What I end up with / الناتج |
|---|---|---|
| 1 | Set up Python, PyTorch, and CUDA / أجهّز Python وPyTorch وCUDA | A working environment / بيئة تشغيل سليمة |
| 2 | Create my project structure / أنشئ هيكلية المشروع | Project skeleton |
| 3 | Choose data sources and check licenses / أحدد مصادر البيانات وأتحقق من التراخيص | Data Source Registry |
| 4 | Collect Arabic text / أجمع النصوص العربية | Raw Corpus |
| 5 | Normalize and throw out bad data / أطبّع النصوص وأتخلص من البيانات السيئة | Clean Corpus |
| 6 | Deduplicate and split / أزيل التكرار وأقسّم البيانات | Train/Validation splits |
| 7 | Write BPE and test encoding / أكتب BPE وأختبر الترميز | Custom Tokenizer |

### What I should have by the end of the week | ما يجب أن يكون عندي نهاية الأسبوع

- `data/raw/`
- `data/processed/`
- `data/splits/`
- `tokenizer/bpe.py`
- `tokenizer/train_tokenizer.py`
- `tokenizer/tokenizer.json`

### I'm done when | أعتبر نفسي أنهيت الأسبوع عندما

1. I can read Arabic text correctly with UTF-8. / أقرأ النصوص العربية بـ UTF-8 بدون مشاكل.
2. Train and Validation don't overlap at all. / لا يوجد أي تداخل بين Train وValidation.
3. I've written down where each dataset came from and its license. / وثّقت مصدر كل مجموعة بيانات وترخيصها.
4. Encoding and decoding work on my test sentences. / Encoding وDecoding ينجحان على جملي الاختبارية.
5. PAD, UNK, BOS, and EOS exist. / الرموز PAD وUNK وBOS وEOS موجودة.
6. My vocabulary reaches 8,192, or I've documented why it didn't. / وصلت المفردات إلى 8,192 أو وثّقت سبب الاختلاف.
7. I've measured Compression Ratio and Unknown Token Rate. / قسّت Compression Ratio وUnknown Token Rate.

---

## Week 2: The Transformer
## الأسبوع الثاني: الـ Transformer

**My goal:** build a small GPT from zero and check the shapes and the math at every step. I won't move on until the current piece works.

**هدفي:** أبني GPT صغيراً من الصفر وأتحقق من الأبعاد والرياضيات في كل خطوة. لن أنتقل للجزء التالي قبل أن يعمل الحالي.

| Day / اليوم | What I do / ما سأفعله | What I end up with / الناتج |
|---|---|---|
| 8 | Design my model configuration / أصمم Model Configuration | `config.py` |
| 9 | Build token embeddings / أبني Token Embeddings | `embeddings.py` |
| 10 | Build positional embeddings / أبني Positional Embeddings | Position Embeddings |
| 11 | Build causal self-attention / أبني Causal Self-Attention | `attention.py` |
| 12 | Build multi-head attention / أبني Multi-Head Attention | `MultiHeadAttention` |
| 13 | Build the feed-forward layer and Transformer block / أبني Feed Forward وTransformer Block | `transformer_block.py` |
| 14 | Put the GPT model together and test it / أجمّع GPT Model وأختبره | `gpt.py` |

### What I should have by the end of the week | ما يجب أن يكون عندي نهاية الأسبوع

- `model/embeddings.py`
- `model/attention.py`
- `model/transformer_block.py`
- `model/gpt.py`
- `tests/test_model_shapes.py`

### I'm done when | أعتبر نفسي أنهيت الأسبوع عندما

1. My forward pass runs. / Forward Pass يعمل.
2. Tensor shapes match my design. / Tensor Shapes تطابق تصميمي.
3. The causal mask test passes. / Causal Mask Test ينجح.
4. No future information leaks into the current token. / لا تتسرب معلومات المستقبل إلى التوكن الحالي.
5. Backpropagation works. / Backpropagation يعمل.
6. There's no NaN or Inf in my weights or gradients. / لا يوجد NaN أو Inf في الأوزان أو Gradients.
7. I know my exact parameter count. / أعرف عدد Parameters بدقة.
8. I haven't loaded any pretrained weights. / لم أحمّل أي أوزان مسبقة التدريب.

---

## Week 3: Training
## الأسبوع الثالث: التدريب

**My goal:** train the model on Arabic text and keep honest records of what happens.

**هدفي:** أدرّب النموذج على النصوص العربية وأسجّل ما يحدث بأمانة.

| Day / اليوم | What I do / ما سأفعله | What I end up with / الناتج |
|---|---|---|
| 15 | Build the dataset with sliding windows / أبني Dataset وSliding Windows | `dataset.py` |
| 16 | Set up batching and the DataLoader / أجهّز Batching وDataLoader | Training batches |
| 17 | Implement next-token prediction / أنفّذ Next Token Prediction | Loss pipeline |
| 18 | Set up AdamW and the LR scheduler / أعدّ AdamW وLR Scheduler | Optimizer configuration |
| 19 | Add mixed precision and gradient clipping / أضيف Mixed Precision وGradient Clipping | Stable training |
| 20 | Add checkpointing and logging / أنفّذ Checkpointing وLogging | Checkpoint system |
| 21 | Start training and read the results / أبدأ التدريب وأحلل النتائج | First training run |

### What I should have by the end of the week | ما يجب أن يكون عندي نهاية الأسبوع

- `training/dataset.py`
- `training/config.py`
- `training/train.py`
- `training/evaluate.py`
- `checkpoints/`
- `runs/`

### I'm done when | أعتبر نفسي أنهيت الأسبوع عندما

1. Training works on a tiny batch. / التدريب ينجح على دفعة صغيرة.
2. Training loss goes down. / Training Loss ينخفض.
3. I can compute validation loss without updating weights. / أحسب Validation Loss دون تحديث الأوزان.
4. I can save and reload a checkpoint. / أحفظ Checkpoint وأسترجعه بنجاح.
5. I'm logging learning rate, loss, and gradient norm. / أسجّل Learning Rate وLoss وGradient Norm.
6. I'm logging tokens/sec and peak VRAM. / أسجّل Tokens/sec وPeak VRAM.
7. No NaN shows up during training. / لا يظهر NaN أثناء التدريب.
8. I can resume training from a checkpoint. / أستطيع استكمال التدريب من Checkpoint.

---

## Week 4: Evaluation & Release
## الأسبوع الرابع: التقييم والإطلاق

**My goal:** turn the trained model into something I can use, evaluate, and show to other people.

**هدفي:** أحوّل النموذج المدرَّب إلى شيء أستطيع استخدامه وتقييمه وعرضه على الآخرين.

| Day / اليوم | What I do / ما سأفعله | What I end up with / الناتج |
|---|---|---|
| 22 | Write the generation engine / أكتب Generation Engine | `generate.py` |
| 23 | Add temperature sampling / أضيف Temperature Sampling | Sampling |
| 24 | Add top-k sampling / أضيف Top-k Sampling | Top-k |
| 25 | Compute perplexity and study the results / أحسب Perplexity وأحلل النتائج | Evaluation report |
| 26 | Read the generated text and study its errors / أقرأ النصوص المولَّدة وأحلل أخطاءها | Error analysis |
| 27 | Tune the generation settings / أضبط إعدادات التوليد | Generation config |
| 28 | Build the Streamlit interface / أنشئ Streamlit Interface | `app.py` |
| 29 | Test the whole system and write docs / أختبر النظام كاملاً وأكتب التوثيق | System tests |
| 30 | Freeze and evaluate the final version / أثبّت النسخة النهائية وأقيّمها | Release v1.0 |

### What I should have by the end | ما يجب أن يكون عندي في النهاية

- `generation/generate.py`
- `evaluation/`
- `app/app.py`
- `README.md`
- `docs/`
- `checkpoints/best.pt`

### I'm done when | أعتبر نفسي أنهيت المشروع عندما

1. I can load the model from a checkpoint. / أحمّل النموذج من Checkpoint.
2. I give it Arabic text and it continues it. / أعطيه نصاً عربياً فيكمله.
3. Temperature and top-k both work. / Temperature وTop-k يعملان.
4. I've computed perplexity on the test split. / حسبت Perplexity على Test Split.
5. The interface runs on my machine. / الواجهة تعمل محلياً على جهازي.
6. Nothing depends on an external API at runtime. / لا شيء يعتمد على API خارجي أثناء التشغيل.
7. I've written a final performance report. / كتبت تقرير أداء نهائياً.
8. I've documented the model's known limitations. / وثّقت القيود المعروفة للنموذج.

---

## 3. Risks I Need to Watch | المخاطر التي يجب أن أنتبه لها

| Risk / الخطر | What happens / ماذا يحدث | What I'll do / ما سأفعله |
|---|---|---|
| Limited VRAM / محدودية VRAM | CUDA out-of-memory | Lower batch size, use gradient accumulation / أقلل Batch Size وأستخدم Gradient Accumulation |
| Bad data / ضعف جودة البيانات | Weak generation | Clean it and read real samples / أنقّي البيانات وأراجع عينات حقيقية |
| Unstable loss / عدم استقرار Loss | Training fails | Gradient clipping, lower learning rate / Gradient Clipping وLearning Rate أقل |
| Overfitting | Poor validation results | Deduplicate and watch validation loss / أزيل التكرار وأراقب Validation Loss |
| Slow training / بطء التدريب | I don't finish on time | Shrink the model and sequence length / أصغّر النموذج وSequence Length |
| Tokenizer bugs / أخطاء Tokenizer | Garbled text | Round-trip tests |
| Corrupted checkpoint / تلف Checkpoint | I lose my training | Save regularly and keep backups / أحفظ دورياً وأحتفظ بنسخ احتياطية |
| Language imbalance / اختلال التوازن اللغوي | Weak on some kinds of text | Check my source distribution / أفحص توزيع المصادر |
| Unicode issues | Broken characters | UTF-8 and Arabic text tests / UTF-8 واختبارات Arabic Text |
| Data leakage / تسرب البيانات | Evaluation lies to me | Split by document before making windows / أقسّم على مستوى الوثيقة قبل إنشاء النوافذ |

### When I run out of VRAM | عندما تنفد الذاكرة

**English:** If I hit an out-of-memory error, I'll go through these in order:

1. Reduce the micro batch size.
2. Turn on gradient accumulation.
3. Use mixed precision.
4. Temporarily shorten the context length.
5. Reduce the embedding dimension or the number of layers.
6. Use gradient checkpointing if I really need it.

**Rule for myself:** change one thing at a time and write down what it did. If I change five things at once, I'll never know what actually helped.

**العربية:** إذا ظهر خطأ OOM، سأجرّب الخطوات التالية بالترتيب:

1. أقلل Micro Batch Size.
2. أفعّل Gradient Accumulation.
3. أستخدم Mixed Precision.
4. أقلل Context Length مؤقتاً.
5. أقلل Embedding Dimension أو عدد الطبقات.
6. أستخدم Gradient Checkpointing إذا احتجت إليه فعلاً.

**قاعدة لنفسي:** أغيّر شيئاً واحداً في كل مرة وأكتب أثره. إذا غيّرت خمسة أشياء معاً فلن أعرف أبداً ما الذي ساعد فعلاً.

---

## 4. How I'll Know I Succeeded | كيف سأعرف أنني نجحت

**English:** I'll count this project as a success when:

- My model runs from random weights, with no ready-made language model behind it.
- My tokenizer encodes and decodes correctly.
- The model actually learns to predict the next token.
- Its validation loss beats a sensible baseline.
- My attention has no future-leakage problems.
- I can resume training from a checkpoint.
- I can run generation locally.
- My reports are reproducible, so I can re-run them and get the same story.

**العربية:** سأعتبر المشروع ناجحاً عندما:

- يعمل نموذجي من أوزان عشوائية دون أي نموذج لغوي جاهز خلفه.
- ينجح الـ Tokenizer عندي في الترميز وفك الترميز.
- يتعلم النموذج فعلاً توقّع التوكن التالي.
- يكون Validation Loss أفضل من Baseline مناسب.
- لا توجد مشاكل تسرب مستقبلي في Attention.
- أستطيع استكمال التدريب من Checkpoint.
- أستطيع تشغيل التوليد محلياً.
- تكون تقاريري قابلة لإعادة الإنتاج، فأعيد تشغيلها وأحصل على النتيجة نفسها.
