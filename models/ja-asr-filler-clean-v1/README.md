# ja-asr-filler-clean-v1

Code for **ja-asr-filler-clean-v1**, a small token-classification model that marks disfluencies in Japanese ASR transcripts — fillers, repetitions, and the abandoned first half of self-repairs — and returns their character spans for removal in post-processing. It is designed as a preprocessing part for making transcripts readable, e.g. ahead of ja-punct-restore-v1 (model #3 in this repository). The model only returns spans; applying the deletion is up to the caller.

- Model weights (Hugging Face): https://huggingface.co/japan-opendata/ja-asr-filler-clean-v1
- Model page: https://jpopendata.jp/models/ja-asr-filler-clean-v1/

## Highlights (from the model card)

- Sealed test (2,000 items): wrongly deleted 0.20 characters per 1,000 characters of clean text, and 0.33 per 1,000 characters of meaningful text in disfluent sentences
- Filler removal recall 0.993; self-repair handling accuracy 0.962
- Weaker point, stated honestly on the card: repetition recall 0.769
- Hand-written ASR-style check set (80 sentences): 0.9375 exact match, no false deletions on clean sentences
- FP32 ONNX outputs matched PyTorch on all evaluated sentences (about 29 ms per sentence on CPU)
- Training data is clean public text (Digital Agency press-conference texts, e-Gov statutes under PDL1.0, public-domain Aozora Bunko, synthetic spoken text) with rule-injected disfluencies, split by source group across train/validation/sealed sets
- Base model: tohoku-nlp/bert-base-japanese-v3. Model license: Apache 2.0

## Contents

- `code/` — the full pipeline: clean-source collection, synthetic disfluency injection, handcrafted ASR-style data building, training, threshold tuning and selection, sealed evaluation and metrics, ONNX export, packaging, and the reference inference script (`infer_filler_clean.py`)

Weights are not in this repository; they live on Hugging Face.
