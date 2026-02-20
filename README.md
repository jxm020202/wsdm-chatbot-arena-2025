# WSDM Cup 2025 — Multilingual Chatbot Arena

Kaggle competition: predict human preference between two LLM responses across multiple languages. Built a reward model for RLHF by fine-tuning Gemma-2 9B with QLoRA.

## Notebooks

| # | Notebook | Approach |
|---|----------|----------|
| 1 | `01-eda.ipynb` | Token length analysis with Gemma tokenizer |
| 2 | `02-lgbm-baseline.ipynb` | LightGBM + TF-IDF + sentiment + language features |
| 3 | `03-deberta-ensemble.ipynb` | DeBERTaV3 embeddings + XLM-RoBERTa zero-shot + LightGBM |
| 4 | `04-gemma2-full-pipeline.ipynb` | Gemma-2 9B QLoRA fine-tuning, dual-GPU inference, TTA |

## Key Techniques

- **QLoRA**: 4-bit NF4 quantization, rank-64 LoRA on layers 16-41
- **Progressive scaling**: 128 → 1000 token context, 240 → 2400 training samples
- **Dual-GPU inference**: ThreadPoolExecutor parallel prediction
- **Test-time augmentation**: Response swapping to cancel position bias

## Deep Dive

See [`DEEP_DIVE.md`](DEEP_DIVE.md) for a comprehensive guide covering all concepts, code, what worked/didn't, and interview talking points.

## Stack

HuggingFace Transformers, PEFT, Accelerate, bitsandbytes, LightGBM, scikit-learn
