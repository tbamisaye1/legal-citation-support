# Legal citation support detector

Fine-tunes a small transformer encoder to score whether a **passage supports a legal claim**.

This sits under legal / policy Q&A tools as a check against unsupported or invented authority — not as a replacement for a lawyer.

## What it does

**Input:** `(claim, passage)`  
**Output:** support label / score (e.g. supports vs does not support; dataset-dependent labels such as Supported / Refuted / Overruled on CaseFacts)

**Not in scope:** predicting crime, defendants, or risk scores.

## Why

Models used near legal work can invent citations or misuse real ones. A support classifier is a measurable guardrail: same craft as citation-fidelity evals, trained and reported openly.

## Stack

- Python 3.10+
- PyTorch
- Hugging Face `transformers` + `datasets`
- scikit-learn (metrics)
- pandas

Techniques: transformer encoder, cross-entropy loss, Adam, train/val evaluation, regularization (dropout / weight decay).

## Data

Preferred ready-made sets (start with one):

| Dataset | Source | Role |
| --- | --- | --- |
| **CaseFacts** | Hugging Face `IDIRLab/casefacts` | Best first path — legal claims vs SCOTUS-related labels |
| **FEVER** | Hugging Face `fever` (Kaggle mirrors exist) | Warm-up on claim–evidence support/refute |
| **LIAR** | Kaggle | Short political statements — optional policy-adjacent practice |
| DIY pairs | CourtListener / CAP | You cut claim–passage pairs yourself (slower) |

Raw downloads go under `data/raw/` (gitignored). Processed tables under `data/processed/` (gitignored).

## Repo layout

```
data/
  raw/           # downloaded datasets (not committed)
  processed/     # cleaned splits (not committed)
notebooks/       # exploration
src/             # training / eval scripts you write
artifacts/       # checkpoints (not committed)
requirements.txt
README.md
```

## Setup

```bash
cd legal-citation-support
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional: copy `.env.example` to `.env` if you add API keys later. Training on CaseFacts / FEVER does not require a paid API.

## How to run (fill in as you build)

1. Load / download a dataset into `data/raw/`.
2. Build train/val/test splits → `data/processed/`.
3. Train encoder + classification head.
4. Evaluate (precision, recall, F1; inspect word-overlap failures).
5. Save metrics and a short error analysis in `artifacts/` or `docs/`.

Exact commands will live here once the scripts exist, e.g.:

```bash
# examples — replace with your real entrypoints
python src/download_data.py
python src/train.py --config configs/default.yaml
python src/evaluate.py --checkpoint artifacts/best.pt
```

## Results

*(Add a table after your first run: dataset, model, F1 / accuracy, notes on failure modes.)*

## Status

In progress — scaffolding only.

## License

Choose one when you publish (MIT is fine for a personal portfolio project). Add a `LICENSE` file before making the repo public if you care about reuse terms.
