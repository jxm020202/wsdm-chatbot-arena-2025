# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A Kaggle competition portfolio for the WSDM Cup 2025 — Multilingual Chatbot Arena. The task: predict which of two LLM responses a human preferred, across 20+ languages. This repo contains 4 Jupyter notebooks and a detailed writeup.

## Repository Structure

- `01-eda.ipynb` — Token length analysis with Gemma tokenizer, truncation strategy design
- `02-lgbm-baseline.ipynb` — Classical ML: TF-IDF (char/word n-grams) + handcrafted features (sentiment, formatting, language detection) + LightGBM
- `03-deberta-ensemble.ipynb` — DeBERTaV3 multilingual embeddings + XLM-RoBERTa zero-shot sentiment + LightGBM
- `04-gemma2-full-pipeline.ipynb` — **Main notebook**: Gemma-2 9B QLoRA fine-tuning (training v1→v2), dual-GPU inference with TTA, per-language evaluation
- `DEEP_DIVE.md` — Comprehensive guide covering all concepts, approaches, code explanations, and interview talking points

## Key Technical Stack

- **Model**: Gemma-2 9B 4-bit (via `unsloth/gemma-2-9b-it-bnb-4bit`)
- **Fine-tuning**: QLoRA via HuggingFace `peft` + `transformers` + `bitsandbytes`
- **Training**: HuggingFace `Trainer` with `adamw_8bit`, fp16
- **LoRA config**: r=64, alpha=128, target=[q_proj, k_proj, v_proj], freeze layers 0-15
- **Inference**: Dual-GPU parallel via `ThreadPoolExecutor`, TTA (response swapping + logit averaging)
- **Baselines**: LightGBM, DeBERTaV3 (keras-nlp), XLM-RoBERTa (zero-shot), TextBlob, langid

## Notes

- All notebooks were designed for Kaggle's GPU environment (2x T4). They reference `/kaggle/input/` paths.
- The consolidated `04-gemma2-full-pipeline.ipynb` has 4 parts — they're meant to be read sequentially, not run as one notebook.
- `DEEP_DIVE.md` is the primary reference document. Read it to understand everything done in this competition.
