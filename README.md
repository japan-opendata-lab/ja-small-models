# ja-small-models

Training, evaluation, data-generation and inference code for the small Japanese AI models built by [Japan Open Data Lab](https://jpopendata.jp).

This repository contains **code only**. Model weights are published on Hugging Face (linked below for each model) — that is the canonical home of the weights. Datasets, where public, also live on Hugging Face.

## Models

- **ja-pii-ner-v1** — Japanese personal-information (PII) detection, token classification over 18 entity types.
  Weights: https://huggingface.co/japan-opendata/ja-pii-ner-v1
  About: https://jpopendata.jp/models/ja-pii-ner-v1/
- **ja-injection-guard-v1** — Japanese prompt-injection detection, text classification tuned to keep false positives low.
  Weights: https://huggingface.co/japan-opendata/ja-injection-guard-v1
  About: https://jpopendata.jp/models/ja-injection-guard-v1/
- **ja-punct-restore-v1** — Japanese punctuation restoration for ASR transcripts, character-level token classification.
  Weights: https://huggingface.co/japan-opendata/ja-punct-restore-v1
  About: https://jpopendata.jp/models/ja-punct-restore-v1/
- **ja-doc-classify-v1** — Japanese business-document router: 8 domains, 43 document types with confidence-based rejection, and a high-sensitivity flag.
  Weights: https://huggingface.co/japan-opendata/ja-doc-classify-v1
  About: https://jpopendata.jp/models/ja-doc-classify-v1/
- **ja-phish-guard-v1** — Japanese phishing, fraud and spam detection, five-class text classification with a risk score.
  Weights: https://huggingface.co/japan-opendata/ja-phish-guard-v1
  About: https://jpopendata.jp/models/ja-phish-guard-v1/
- **ja-error-detect-v1** — Japanese error-span detection for proofreading: flags likely-wrong spans across 6 error types, without proposing corrections.
  Weights: https://huggingface.co/japan-opendata/ja-error-detect-v1
  About: https://jpopendata.jp/models/ja-error-detect-v1/
- **ja-address-ner-v1** — Japanese address extraction and decomposition with a dictionary linker that assigns municipality codes, or honestly returns "undetermined".
  Weights: https://huggingface.co/japan-opendata/ja-address-ner-v1
  About: https://jpopendata.jp/models/ja-address-ner-v1/
- **ja-toxicity-guard-v1** — Japanese multi-label toxicity detection (7 labels) for prioritising human review, designed to leave legitimate criticism and quotation alone.
  Weights: https://huggingface.co/japan-opendata/ja-toxicity-guard-v1
  About: https://jpopendata.jp/models/ja-toxicity-guard-v1/
- **ja-reading-tagger-v1** — Japanese reading tagger for furigana and text-to-speech: context-aware readings per span, specialised in homographs dictionaries cannot disambiguate.
  Weights: https://huggingface.co/japan-opendata/ja-reading-tagger-v1
  About: https://jpopendata.jp/models/ja-reading-tagger-v1/
- **ja-nli-v1** — Japanese natural language inference (entailment / neutral / contradiction) for verifying generated text against its sources, trained only on synthetic data from commercially clean materials.
  Weights: https://huggingface.co/japan-opendata/ja-nli-v1
  About: https://jpopendata.jp/models/ja-nli-v1/
- **ja-sentiment-v1** — Japanese sentiment classifier (positive / neutral / negative probabilities) trained only on verified synthetic data from commercially clean sources.
  Weights: https://huggingface.co/japan-opendata/ja-sentiment-v1
  About: https://jpopendata.jp/models/ja-sentiment-v1/
- **ja-asr-filler-clean-v1** — Marks disfluencies (fillers, repetitions, self-repair fragments) in Japanese ASR transcripts and returns their spans for removal.
  Weights: https://huggingface.co/japan-opendata/ja-asr-filler-clean-v1
  About: https://jpopendata.jp/models/ja-asr-filler-clean-v1/

More models will be added here as they are released. The full model shelf is at https://jpopendata.jp/models/ (pages in Japanese).

## Layout

- `models/<model-id>/code/` — training, evaluation and data-generation scripts
- `models/<model-id>/examples/` — inference examples and small utilities (where a model ships them)

Each model folder has its own short README describing what is included.

## License

Code in this repository: MIT (see `LICENSE`). Model weights are published separately on Hugging Face under the license stated on each model card.
