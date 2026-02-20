# WSDM Cup 2025 — Multilingual Chatbot Arena: Complete Deep Dive

**Competition**: [Kaggle - WSDM Cup Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
**Duration**: Nov 18, 2024 → Feb 3, 2025 | **Prize**: $50K USD | **Kaggle user**: jxm222

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [The Dataset](#2-the-dataset)
3. [Approach 1: Classical ML Baseline](#3-approach-1-classical-ml-baseline)
4. [Approach 2: DeBERTa Embeddings + Ensemble](#4-approach-2-deberta-embeddings--ensemble)
5. [Approach 3: Gemma-2 QLoRA Fine-Tuning](#5-approach-3-gemma-2-qlora-fine-tuning)
6. [Inference Techniques](#6-inference-techniques)
7. [What Top Solutions Did Differently](#7-what-top-solutions-did-differently)
8. [Concepts Reference](#8-concepts-reference)
9. [Skills Demonstrated](#9-skills-demonstrated)

---

## 1. The Problem

The Chatbot Arena (by LMSYS) is a platform where users chat with two anonymous LLMs side-by-side and vote on which response they prefer. The competition task: **given a prompt and two LLM responses, predict which one the human preferred**.

This is essentially building a **reward model / auto-rater** — the same component used in RLHF (Reinforcement Learning from Human Feedback) to train models like ChatGPT. If you can predict human preference accurately, you can use that signal to train better language models without needing expensive human annotators for every sample.

**Why it's hard**:
- Human preference is subjective and noisy. Two annotators might disagree.
- Preference depends on subtle qualities: accuracy, helpfulness, tone, formatting, reasoning depth — things that surface-level features can't capture.
- The multilingual aspect adds complexity: what "good" looks like varies across languages and cultures.
- The inputs are long. A prompt + two full responses can be 5000+ tokens. You need to understand both responses deeply to judge which is better.

**Formal setup**:
- Input: `(prompt, response_a, response_b)`
- Output: `model_a` or `model_b` (which response won)
- Metric: **Accuracy** (simple classification accuracy on the hidden test set)

---

## 2. The Dataset

**Columns**: `id`, `prompt`, `response_a`, `response_b`, `winner`, `model_a`, `model_b`, `language`

**Key stats** (from `01-eda.ipynb`):
- ~48,000 training samples
- 20+ languages (English, Chinese, Russian, Turkish, Korean, Slovak, etc.)
- Token length distributions (using Gemma tokenizer):
  - Prompts: median ~100 tokens, but long tail up to 2000+
  - Responses: median ~300-500 tokens, can go to 3000+
  - Combined (prompt + both responses): at 1800 tokens you capture ~85-88% of samples

The EDA notebook computed percentile breakpoints to decide truncation strategy:
```python
# From 01-eda.ipynb — computing how much data you lose at each max_length
for ml in range(800, 3001, 200):
    percentile = np.mean(combined_token_lengths_np <= ml) * 100
    print(f"{ml}\t\t{percentile:.2f}%")
```

**Truncation strategy designed** (in `01-eda.ipynb`):
- Cap prompt at 516 tokens
- Remaining budget (1800 - prompt_length) split equally between response_a and response_b
- This ensures both responses get fair representation even when one is very long

---

## 3. Approach 1: Classical ML Baseline

**Notebook**: `02-lgbm-baseline.ipynb`

**Idea**: Can we predict human preference from surface-level text features without understanding the actual content?

### Feature Engineering

**Text statistics** (for each of prompt, response_a, response_b):
```python
# From 02-lgbm-baseline.ipynb
df[f"{col}_len"] = df[col].str.len()                    # response length
df[f"{col}_spaces"] = df[col].str.count("\s")            # whitespace count
df[f"{col}_punct"] = df[col].str.count(",|\.|!")         # punctuation
df[f"{col}_question_mark"] = df[col].str.count("\?")     # questions
df[f"{col}_formatting_chars"] = df[col].str.count("\*|\_")  # markdown formatting
df[f"{col}_math_chars"] = df[col].str.count("\-|\+|\=")  # math expressions
df[f"{col}_curly_balance"] = df[col+"_curly_open"] - df[col+"_curly_close"]  # bracket balance
df[f"{col}_json"] = df[col].str.lower().str.count("json")  # JSON mentions
df[f"{col}_lower"] = df[col].str.count("[a-z]") / df[col+"_len"]  # lowercase ratio
df[f"{col}_upper"] = df[col].str.count("[A-Z]") / df[col+"_len"]  # uppercase ratio
df[f"{col}_chinese"] = df[col].str.count(r'[\u4e00-\u9fff]+') / df[col+"_len"]  # CJK ratio
```

The intuition: humans tend to prefer longer, better-formatted responses with proper structure. These features capture formatting quality without understanding content.

**Sentiment analysis** (TextBlob):
```python
def sentiment_analysis(text):
    blob = TextBlob(text)
    return blob.sentiment.polarity  # -1.0 to 1.0
```
TextBlob is a simple rule-based sentiment analyzer. It's not great for multilingual text, but it's a feature.

**Language detection** (langid):
```python
import langid
def detect_language(text):
    lang, _ = langid.classify(text)
    return lang
```
Language might correlate with which models perform better (e.g., certain LLMs are better at Chinese).

**TF-IDF features**:
```python
vectorizer_char = TfidfVectorizer(sublinear_tf=True, analyzer='char', ngram_range=(1,2), max_features=50000)
vectorizer_word = TfidfVectorizer(sublinear_tf=True, analyzer='word', min_df=3)
```
Character n-grams capture subword patterns across languages. Word TF-IDF captures topic-level signals.

**Model**: LightGBM classifier with early stopping.

**Why this approach is limited**: Surface features can tell you "response B is longer and better formatted" but can't tell you "response B actually answered the question correctly." Human preference is mostly about content quality, which requires understanding the text.

---

## 4. Approach 2: DeBERTa Embeddings + Ensemble

**Notebook**: `03-deberta-ensemble.ipynb`

**Idea**: Use a pre-trained multilingual transformer (DeBERTa) to create embeddings that capture semantic meaning, then feed those into LightGBM alongside handcrafted features.

### Architecture

```
prompt + response_a  →  DeBERTaV3  →  GlobalAvgPool  →  embedding_a (768d)
prompt + response_b  →  DeBERTaV3  →  GlobalAvgPool  →  embedding_b (768d)
                                                              ↓
                              [embedding_a | embedding_b | sentiment | word_counts]
                                                              ↓
                                                          LightGBM
                                                              ↓
                                                      model_a / model_b
```

**DeBERTa embedding extraction** (using Keras NLP):
```python
# From 03-deberta-ensemble.ipynb
PRESET = "deberta_v3_base_multi"   # multilingual DeBERTa
SEQUENCE_LENGTH = 128              # <-- this was the bottleneck

preprocessor = keras_nlp.models.DebertaV3Preprocessor.from_preset(preset=PRESET, sequence_length=SEQUENCE_LENGTH)
backbone = keras_nlp.models.DebertaV3Backbone.from_preset(preset=PRESET)

# Process both responses through the same backbone
response_a_input = {k: v[:, 0, :] for k, v in inputs.items()}
embed_a = backbone(response_a_input)
pooled_a = keras.layers.GlobalAveragePooling1D()(embed_a)  # (batch, 768)

response_b_input = {k: v[:, 1, :] for k, v in inputs.items()}
embed_b = backbone(response_b_input)
pooled_b = keras.layers.GlobalAveragePooling1D()(embed_b)  # (batch, 768)

# Concatenate: (batch, 1536)
embeds = keras.layers.Concatenate(axis=-1)([pooled_a, pooled_b])
```

**XLM-RoBERTa zero-shot sentiment** — an alternative to TextBlob that works multilingually:
```python
# From 03-deberta-ensemble.ipynb
zero_shot_classifier = pipeline(
    "zero-shot-classification",
    model="joeddav/xlm-roberta-large-xnli",  # trained on Natural Language Inference
    device=0
)
candidate_labels = ["positive", "negative", "neutral"]
result = zero_shot_classifier(text, candidate_labels)
```
This model was trained on XNLI (cross-lingual NLI), so it works across languages. It's repurposed here for sentiment classification using zero-shot transfer.

**Why this was creative but limited**:
- SEQUENCE_LENGTH=128 was way too short. At 128 tokens, you lose >90% of response content.
- DeBERTa embeddings from 128 tokens of a 2000-token response aren't very informative.
- The two-stage approach (embeddings → LightGBM) means the final classifier can only work with whatever the embeddings captured.
- A better approach would be end-to-end fine-tuning where the model learns to compare responses directly.

**What would have improved this**:
- Increase SEQUENCE_LENGTH to 512-1024 (would need more GPU memory)
- Use DeBERTa directly for classification (add a classification head) instead of extracting embeddings
- Or just use a larger model that can handle longer contexts natively (→ Gemma-2)

---

## 5. Approach 3: Gemma-2 QLoRA Fine-Tuning

**Notebook**: `04-gemma2-full-pipeline.ipynb` (consolidated)

This was the main approach and the one that produced the best results. The key insight: use a large pre-trained LLM as a "judge" — fine-tune it to predict which response a human would prefer.

### Why Gemma-2?

Gemma-2 9B is Google's open-weight model with:
- 9 billion parameters (big enough to understand nuance)
- Instruction-tuned (already understands prompts and responses)
- Available in 4-bit quantized form (fits on Kaggle's T4/P100 GPUs)
- 42 transformer layers, 8192 hidden dim

### QLoRA — How it Works

**Problem**: Fine-tuning all 9B parameters requires ~36GB of GPU memory in fp16. Kaggle gives you 2x T4 GPUs (16GB each).

**Solution**: QLoRA (Quantized Low-Rank Adaptation)

1. **Quantization**: Load the base model in 4-bit (NF4 format). This compresses 9B params from ~18GB to ~5GB.
2. **LoRA**: Instead of updating all weights, add small trainable matrices to specific layers.

```
Original weight: W (shape: 8192 x 8192 = 67M params per layer)
LoRA decomposition: W + BA where B (8192 x r) and A (r x 8192)
With r=64: only 8192*64*2 = ~1M trainable params per layer
```

3. **Selective application**: Only add LoRA to Q, K, V projection matrices in layers 16-41.

```python
# From 04-gemma2-full-pipeline.ipynb
lora_config = LoraConfig(
    r=64,                                    # rank — controls capacity
    lora_alpha=128,                          # scaling factor (= r * 2)
    target_modules=["q_proj", "k_proj", "v_proj"],  # only attention projections
    layers_to_transform=[i for i in range(42) if i >= 16],  # skip first 16 layers
    lora_dropout=0.05,
    task_type=TaskType.SEQ_CLS,              # sequence classification
)
```

**Why freeze early layers?** Early layers learn general language features (syntax, morphology). Later layers learn task-specific features. For preference prediction, you want to modify the later reasoning layers while keeping basic language understanding intact. This also reduces trainable parameters and training time.

**Why `lora_alpha = 2 * lora_r`?** The LoRA scaling formula is `delta_W = (alpha/r) * BA`. With alpha=2r, the effective scaling is 2.0, meaning the LoRA updates have moderate influence relative to the frozen base weights.

### Training Evolution: v1 → v2

| Parameter | v1 (first attempt) | v2 (scaled up) | Why the change |
|-----------|-------------------|----------------|----------------|
| `lora_r` | 16 | 64 | More capacity to learn nuanced preference signals |
| `max_length` | 128 | 1000 | 128 tokens lost >90% of response content |
| `data_fraction` | 0.5% (~240 samples) | 5% (~2400 samples) | More data = better generalization |
| `batch_size` | 2 | 8 | Larger effective batch for stable gradients |
| `from_checkpoint` | fresh init | checkpoint-9th | Transfer learning — build on prior training |

**Key code difference** — v2 loads from a prior checkpoint:
```python
# v1: fresh LoRA initialization
model = get_peft_model(model, lora_config)

# v2: load existing LoRA weights, continue training
model = PeftModel.from_pretrained(model, "/kaggle/input/checkpoint-9th", device_map="auto")
```

### Input Formatting

Two approaches were tried:

**Tagged format** (v1 and final inference):
```
<prompt>: How do you make pasta?

<response_a>: Boil water, add pasta...

<response_b>: First, bring a large pot of salted water...
```

**Sep token format** (v2 training):
```
How do you make pasta? </s> Boil water, add pasta... </s> First, bring a large pot...
```

The tagged format is more explicit — the model clearly sees which section is which. The sep token approach relies on the model learning the structure from the special token.

### The `Gemma2ForSequenceClassification` Model

This is a standard HuggingFace classification model built on Gemma-2:
```
Input tokens → Gemma-2 backbone (42 layers) → last hidden state → classification head → logits
```

The classification head is a simple linear layer: `hidden_dim (8192) → num_labels (2)`.

With `num_labels=2`, output logits are `[logit_model_a, logit_model_b]`. Apply softmax to get probabilities.

Note: some checkpoints from the previous LMSYS competition used `num_labels=3` (model_a, model_b, tie). The WSDM competition only has 2 labels, so later training used `num_labels=2`.

---

## 6. Inference Techniques

### Dual-GPU Parallel Inference

Kaggle provides 2x GPUs. To use both:
```python
# From 04-gemma2-full-pipeline.ipynb
# Load same model on both GPUs
model_0 = Gemma2ForSequenceClassification.from_pretrained(cfg.gemma_dir, device_map="cuda:0")
model_1 = Gemma2ForSequenceClassification.from_pretrained(cfg.gemma_dir, device_map="cuda:1")
model_0 = PeftModel.from_pretrained(model_0, cfg.lora_dir)
model_1 = PeftModel.from_pretrained(model_1, cfg.lora_dir)

# Split data into 2 halves, run in parallel
data = data.sort_values("length", ascending=False)  # sort for efficient dynamic padding
sub_1 = data.iloc[0::2].copy()  # even indices → GPU 0
sub_2 = data.iloc[1::2].copy()  # odd indices → GPU 1

with ThreadPoolExecutor(max_workers=2) as executor:
    results = executor.map(inference, (sub_1, sub_2), (model_0, model_1), (device_0, device_1))
```

**Why sort by length?** Dynamic padding pads each batch to the longest sequence in that batch. If you sort by length, sequences in the same batch have similar lengths → less wasted padding → faster inference.

**Why interleave (even/odd) instead of first-half/second-half?** After sorting by length, the first half would be all long sequences and the second half all short. One GPU would be much slower than the other. Interleaving ensures both GPUs get a mix of long and short sequences.

### Test-Time Augmentation (TTA)

**The insight**: LLMs have **position bias** — they tend to favor whichever response comes first. If response_a is presented first, the model might be biased toward predicting model_a regardless of quality.

**The fix**: Run inference twice — once with the original order, once with responses swapped. Average the predictions.

```python
# Original order: prompt + response_a + response_b
data["input_ids"], data["attention_mask"] = tokenize(prompt, response_a, response_b)

# Swapped order: prompt + response_b + response_a
aug_data["input_ids"], aug_data["attention_mask"] = tokenize(prompt, response_b, response_a)
```

**Evolution of TTA averaging**:

Early approach — average probabilities (used in eval notebook):
```python
proba = result_df[["winner_model_a", "winner_model_b", "winner_tie"]].values
tta_proba = tta_result_df[["winner_model_b", "winner_model_a", "winner_tie"]].values
# Note the column swap ^ — because in TTA, what was "model_a winning" becomes "model_b winning"
proba = proba * 0.45 + tta_proba * 0.55  # weighted average
```

Final approach — average logits, then softmax (more principled):
```python
# Merge by id to ensure correct alignment
merged = pd.merge(result_df, tta_result_df[["id", "logits_a", "logits_b"]], on="id", suffixes=("", "_tta"))
merged["logits_a_final"] = (merged["logits_a"] + merged["logits_a_tta"]) / 2.0
merged["logits_b_final"] = (merged["logits_b"] + merged["logits_b_tta"]) / 2.0
final_probs = softmax(torch.tensor(merged[["logits_a_final", "logits_b_final"]].values), dim=-1)
```

**Why average logits instead of probabilities?** Logits are in an unconstrained space where averaging is more natural. Averaging probabilities can be skewed by confident predictions (e.g., averaging 0.99 and 0.01 gives 0.5, but averaging the corresponding logits gives a result that still leans toward the confident side). In practice, the difference is usually small, but logit averaging is theoretically cleaner.

### Smart Tokenization (Budget Splitting)

The eval notebook used a smarter truncation strategy than simple concat+truncate:

```python
# From 04-gemma2-full-pipeline.ipynb — Part 3
def tokenize_shape(prompt, response_a, response_b, tokenizer, max_length):
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a = tokenizer(response_a, add_special_tokens=False)["input_ids"]
    b = tokenizer(response_b, add_special_tokens=False)["input_ids"]

    for i, _p in enumerate(p):
        # Cap prompt at 1/3 of total budget
        if len(_p) > max_length // 3:
            _p = _p[-max_length // 3:]  # keep the END of prompt (more informative)
        # Split remaining budget equally between responses
        rl = (max_length - len(_p)) // 2
        # Keep the END of each response (conclusions > introductions)
        input_ids = [bos] + _p + a[i][-rl:] + b[i][-rl:] + [eos]
```

**Why keep the end, not the start?** For prompts: the actual question is usually at the end. For responses: conclusions and final answers are at the end. Truncating from the start preserves the most informative parts.

---

## 7. What Top Solutions Did Differently

The winning solutions scored 70%+ accuracy. Here's what they did that we didn't:

### Pseudo-Labeling with External Data
Winners used ~560K training samples (vs our ~2400). They generated additional training data by:
1. Taking open-source DPO (Direct Preference Optimization) datasets (~10 datasets like RLHFlow)
2. Taking 1M prompts and generating responses with different LLMs via API
3. Using fine-tuned "judge" models (Gemma-2 9B, Llama-3.3 70B, Qwen2.5 72B) to label which response is better
4. Training on all of this combined data

**What we could have done**: Even using just the competition training data more fully (100% instead of 5%) would have helped significantly.

### Knowledge Distillation
Train a larger model (70B), then distill its knowledge into a smaller one (9B/14B). The smaller model runs faster at inference while retaining most of the accuracy.

### Multi-Model Ensembles
Instead of one Gemma-2 9B model, top solutions trained multiple models (Gemma-2, Qwen2.5, Llama-3.3) and averaged their predictions. Different model families make different errors, so ensembling reduces variance.

### Weighted LoRA Merging
The adapted LMSYS solution (which we studied but didn't fully utilize) merged multiple LoRA checkpoints:
```python
# From the adapted LMSYS winner code
# Weighted average of LoRA weight matrices from 2 different training runs
merged_weights[key] = 0.7 * lora_weights_1[key] + 0.3 * lora_weights_2[key]
```
This is a form of model ensembling that doesn't increase inference cost — you merge the weights offline and load a single model.

### Longer Context
Top solutions used max_length=2500 with careful truncation. We topped out at 1550 due to GPU memory constraints with batch_size=4.

---

## 8. Concepts Reference

### Quantization (4-bit / NF4)
Storing model weights in 4 bits instead of 16/32 bits. NF4 (Normal Float 4) is a quantization format designed for neural networks — it distributes the 16 possible values according to a normal distribution, which matches how neural network weights are typically distributed. This gives better accuracy than uniform 4-bit quantization.

### LoRA (Low-Rank Adaptation)
Instead of fine-tuning W directly, decompose the update as W_new = W_frozen + BA where B and A are small matrices. The "rank" r controls the capacity: higher r = more parameters = more expressive but slower to train.

### QLoRA
Combines quantization (base model in 4-bit) with LoRA (trainable adapters in fp16). The gradients flow through the quantized base model but only update the LoRA parameters. This is what makes it possible to fine-tune a 9B model on consumer GPUs.

### `prepare_model_for_kbit_training`
A PEFT utility that:
1. Freezes all base model parameters
2. Casts layer norms to fp32 (for training stability)
3. Enables gradient checkpointing (trades compute for memory)

### Sequence Classification with Decoder Models
Decoder models (like Gemma-2) aren't naturally classification models — they generate text. `ForSequenceClassification` adds a linear head on top of the last hidden state. Specifically, it takes the hidden state of the **last token** (since in causal LMs, the last token has attended to all previous tokens and thus has the most information) and projects it to num_labels dimensions.

### Dynamic Padding
Instead of padding all sequences to max_length (wasteful), pad each batch to the longest sequence in that batch. This saves significant compute when sequence lengths vary widely.

### Test-Time Augmentation (TTA)
A technique from computer vision (flip/rotate images, average predictions). For text, the main augmentation for this task is swapping response order. This cancels out position bias and generally gives a small but consistent accuracy boost.

### ThreadPoolExecutor for Multi-GPU
Python's `concurrent.futures.ThreadPoolExecutor` runs functions in separate threads. For PyTorch, this works because:
- Each GPU operates independently
- The GIL is released during CUDA operations
- So two inference threads can truly run in parallel on different GPUs

---

## 9. Skills Demonstrated

### Machine Learning
- Feature engineering for NLP (TF-IDF, character n-grams, text statistics, sentiment)
- Gradient boosting (LightGBM) with early stopping and cross-validation
- Transfer learning (loading pre-trained checkpoints, continuing training)
- Model evaluation (per-class metrics, confusion matrices, per-language analysis)
- Hyperparameter iteration (lora_r, max_length, batch_size, data fraction)

### Deep Learning / NLP
- Transformer architectures (DeBERTa encoder, Gemma-2 decoder)
- Parameter-efficient fine-tuning (QLoRA, LoRA configuration)
- Tokenization strategies (truncation, budget splitting, smart padding)
- Sequence classification with large language models
- Embedding extraction and pooling strategies

### MLOps / Engineering
- Multi-GPU parallel inference with ThreadPoolExecutor
- Test-Time Augmentation (TTA) with response swapping
- Dynamic padding for efficient batching
- Kaggle notebook environment management (wheel files, offline packages)
- LoRA weight merging for ensemble-without-cost

### Libraries Used
- `transformers` (HuggingFace) — model loading, training, tokenization
- `peft` — LoRA/QLoRA configuration and adapter management
- `bitsandbytes` — 4-bit quantization
- `accelerate` — distributed training utilities
- `datasets` — HuggingFace dataset management
- `keras-nlp` — DeBERTa model via Keras
- `scikit-learn` — metrics, TF-IDF, LightGBM pipeline
- `lightgbm` — gradient boosting classifier
- `langid` — language detection
- `TextBlob` — rule-based sentiment analysis

### Data Science
- Exploratory data analysis (token length distributions, percentile analysis)
- Cross-lingual analysis (per-language model performance)
- Progressive experimentation (baseline → encoder → decoder, scaling up gradually)
- Understanding tradeoffs (context length vs memory, model size vs inference speed)

---

## Notebook Index

| File | What It Shows |
|------|--------------|
| `01-eda.ipynb` | Token length distributions, truncation strategy design |
| `02-lgbm-baseline.ipynb` | Classical ML: TF-IDF + handcrafted features + LightGBM |
| `03-deberta-ensemble.ipynb` | Encoder embeddings + zero-shot sentiment + LightGBM |
| `04-gemma2-full-pipeline.ipynb` | **Consolidated**: QLoRA training v1→v2, inference, evaluation, final submission |
