# Legal citation support detector

Fine-tunes a small transformer to score whether a **legal claim is Supported, Refuted, or Overruled** given the authority attached to it.

Meant as a check under legal / policy Q&A tools (unsupported or invented cites), not as a lawyer.

**Not in scope:** predicting crime, defendants, or risk scores.

---

## Why this project

Models used near legal work can invent citations or misuse real ones. A support classifier is a measurable guardrail: train it, evaluate it, report the numbers.

For ML internship / research-adjacent applications (including Schmidt-shaped “measure the failure mode” work):

1. Clear failure mode: unsupported cites.
2. A supervised transformer I actually trained and evaluated.
3. Honest baseline, then a stronger input, not a one-shot demo.

---

## Plan: baseline (v0) → passage model (v1)

### v0: CaseFacts name-only baseline (current)

**Dataset:** Hugging Face [`IDIRLab/casefacts`](https://huggingface.co/datasets/IDIRLab/casefacts)  
(~5.8k train / 500 test). Labels: `Supported`, `Refuted`, `Overruled`.

| Field | Role |
| --- | --- |
| `claim` | Everyday-language legal statement |
| `case_name` | List of case titles (not full opinion text) |
| `overruling_case` | Sometimes another case; often empty |
| `label` | Supported / Refuted / Overruled |

**Model input (v0):** one string from claim + case names + overruling field:

```text
Claim: ...
Cases: Turner v. Murray
Overruling: none
```

**What v0 is for**

- Full pipeline: inspect data → format inputs → map labels → tokenize → fine-tune DistilBERT → report accuracy / macro-F1.
- Baseline numbers and failure analysis.

**What v0 is not**

- Not “the model read the opinion and reasoned about the holding.”
- With only case *names*, the net can fit dataset patterns (claim wording, name associations, overruling cues). Metrics can move. That is not the same as checking a cited passage against a claim.

### Concern after v0

v0 metrics show the pipeline works, but not **what** the model is using. With claim text + case names only, it is hard to tell real support-checking apart from shallow cues. From outside we mostly see loss drop and accuracy / macro-F1 rise. That is not an interpretable legal-context story.

So the next step is intentional.

### v1: RAG-style context (next; same project)

**Hypothesis:** if we attach real case text and train on **claim + passage** in one sequence, the classifier should improve because:

1. The model has supporting or contradicting language to condition on, not just a title.
2. DistilBERT self-attention can link claim tokens to passage tokens; those hidden states should give the classification head a better signal than name-only embeddings.

**How we get passages (v1a, first)**

Use the case file shipped with CaseFacts on GitHub  
([`idirlab/CaseFacts` → `dataset/supreme_court_cases.json`](https://github.com/idirlab/CaseFacts/tree/main/dataset)):

- Download once (scripted, not by hand).
- Match each row’s `case_name` to a case `name`.
- Build `Passage` from fields like `facts` / `api_conclusion` (Oyez-style summaries).
- Save a processed table, then fine-tune the same DistilBERT setup on:

```text
Claim: ...
Passage: ...
```

Compare v1a vs v0 on the same test split (macro-F1, per-class Overruled, error examples).

**Honest limit of v1a:** summaries, not full opinions. Still enough to test the “context + attention” bet without API plumbing.

**Later (v1b):** CourtListener (or similar) API: search by case name → opinion plain text → chunk → optionally pick the chunk with most overlap with the claim. Closer to real opinion language and the product story; more failure modes (name match misses, rate limits, API token). Tracked as a follow-on, not the first v1 cut.

**Same repo, same story.** v0 = measurable but hard to interpret. v1a = CaseFacts case JSON + claim/passage. v1b = full opinions when ready.

Custom classification head (encoder only + our linear head) is a separate stretch after the RAG path.

---

## Stack

- Python 3.10+
- PyTorch
- Hugging Face `transformers` + `datasets`
- scikit-learn (metrics in the terminal; no matplotlib)
- pandas / numpy

Techniques: transformer encoder, cross-entropy, Adam, train/test eval, dropout / weight decay. v1: retrieve text, same encoder.

---

## Repo layout

```
data/
  raw/           # downloads (not committed)
  processed/     # cleaned / joined tables (not committed)
notebooks/
src/
  explore_case_facts.py   # Session A: splits, columns, one example
  prepare_case_facts.py   # Session B: label map + v0 input strings
  train_case_facts.py     # Session C: DistilBERT fine-tune (v0 done)
artifacts/       # checkpoints (not committed)
requirements.txt
README.md
```

---

## Setup

```bash
cd legal-citation-support
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Use **this** project’s `.venv` when running scripts.

Optional: copy `.env.example` to `.env` for a Hugging Face token or later CourtListener keys. CaseFacts download works without a paid API.

---

## How to run (so far)

```bash
python src/explore_case_facts.py
python src/prepare_case_facts.py
python src/train_case_facts.py
```

Local checkpoint (gitignored): `artifacts/casefacts-distilbert-v0/best`

v1 join/train scripts will be listed here when they exist.

---

## Results

| Version | Input | Model | Accuracy | Macro-F1 | Notes |
| --- | --- | --- | --- | --- | --- |
| v0 baseline | claim + case names | DistilBERT-base-uncased, 3 epochs | **0.666** | **0.724** | Name-only; test n=500 (2026-08-21). No full opinions. |
| v1a | claim + CaseFacts case summary | _(TBD)_ | — | — | Next; compare to this row |
| v1b | claim + CourtListener opinion chunk | _(TBD)_ | — | — | Later |

Also later: per-class F1 (Overruled ~457 / 5794 in train), short error analysis.

**Reading v0:** about 2/3 of test rows correct; macro-F1 averages per-class F1 so rare Overruled still counts. Baseline for name-only input. Beat it with passages; do not pitch as full legal reasoning.

---

## Status

- [x] Repo scaffold + dependencies
- [x] Explore CaseFacts (splits / columns)
- [x] Prepare v0 inputs + label map
- [x] Train / eval v0 baseline (`AutoModelForSequenceClassification`)
- [x] Document v0 metrics + limitations
- [ ] Error analysis (sample mistakes; optional per-class F1)
- [ ] v1a: join CaseFacts ↔ `supreme_court_cases.json`, train claim+passage, compare to v0
- [ ] v1b (later): CourtListener opinion retrieve → chunk → classify
- [ ] Stretch (later): custom classification head (dropout + linear 768→3) instead of Auto head

---

## License

Choose one when you publish (MIT is fine for a personal portfolio project). Add a `LICENSE` file before making the repo public if you care about reuse terms.
