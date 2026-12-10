# Name That LLM — Our Solution

**Competition:** [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
(Kaggle, ends 13 January 2027, $50,000 total — the top 10 teams get $5,000 each.)

## What is the task? (simple words)

You get a short piece of writing, about 40–250 words. It was written by one of
18 different AI models (ChatGPT, Claude, Gemini, GLM, Qwen, Kimi and others).
Your job: guess **which AI wrote it**.

- The score is **balanced accuracy**: for each of the 18 models, what fraction
  did you get right — then the average. Guessing at random gives about 0.06
  (1 out of 18). The best public work so far is about 0.73.
- The training data is small: only **2,699 passages** (150 prompts × 18 models).
  Every model answered every prompt, so the *topic* tells you nothing — only
  the **writing style** carries the signal.

## What we built

Three models that look at style in different ways, then blended together:

1. **TF-IDF + LinearSVC / ComplementNB, trained on the Open Pool.**
   The community collected 348,000 extra passages from the same 18 models
   (the "Name That LLM Open Pool" dataset). More examples from the same
   authors is the single biggest gain: our word + character n-gram model
   went from ~0.30 to ~0.48 balanced accuracy just by adding this data.
   We removed every Open Pool passage that is close to a training prompt,
   so nothing leaks.
2. **Style fingerprints.** A small model that only counts habits: how often
   each model uses em dashes (—), colons, semicolons, curly quotes, long
   words, short sentences, and so on. Gemini almost never uses an em dash;
   Claude and GLM use it all the time. This alone separates the *families*
   of models well.
3. **Fine-tuned transformer (DeBERTa-v3-large).** A bigger AI that reads
   the whole passage and learns the style itself. This is the part that
   separates *brothers and sisters* inside one family (for example Claude
   Opus 4.6 vs Claude Opus 4.8), where counting punctuation fails. v6 used
   the base model (184M params); v7 uses large (436M params), loaded
   offline from a Kaggle dataset because this competition forbids
   internet in notebooks. Probe on a T4: batch 16 OOMs (14.56 GB GPU),
   batch 8 / len 256 runs at 0.64 s/step, peak 11.82 GB; batch 8 / len 384
   also OOMs. So v7 trains at batch 8, len 256.

The final answer is a blend of the three, with the blend weights chosen on
out-of-fold predictions (see "How we check our score" below). In v7 the
TF-IDF↔DeBERTa blend weight is tuned on a 30-prompt holdout instead of
guessed.

## How we check our score (honestly)

We use **5-fold cross-validation grouped by prompt**: all 18 answers to one
prompt stay together in the same fold, because the hidden test set uses *new*
prompts. If you split one prompt's answers across train and validation, the
model memorises the prompt's words and the score looks better than it really
is. Every number in this README is measured this way.

| Model | Honest CV balanced accuracy |
|---|---|
| TF-IDF + LogReg, official data only | 0.305 |
| TF-IDF + SVC, + Open Pool (54k rows) | 0.418 |
| TF-IDF + ComplementNB, + Open Pool | 0.286 |
| Style fingerprints only | 0.282 |
| **Final blend: 0.3 SVC + 0.2 style + 0.5 sibling** | **0.463** |
| Prompt-centering (SVD-192, official only) | 0.296 — no help, dropped |
| Sibling specialists alone (family-gated SVC) | 0.416 — no help alone, helps only inside the blend |
| DeBERTa-v3-small fine-tune (CPU) | too slow to run locally (~8s/step); see notebook (GPU) |
| Full blend incl. DeBERTa (Kaggle GPU notebook) | v7 holdout (30 prompts): TF-IDF-side 0.489, DeBERTa-large 0.420, blend w=0.30 → **0.524** — public score pending |

**Leaderboard (live Kaggle scores, not estimates):**

| Version | Model | Public balanced accuracy | Rank |
|---|---|---|---|
| v6 | TF-IDF side + DeBERTa-v3-base, 2 epochs, 30k pool, blend 0.4/0.6 (untuned) | **0.411** | 6508 / 8,783 |
| v7 | TF-IDF side + DeBERTa-v3-**large**, holdout-tuned blend w=0.30, 60k pool, 2 epochs | **0.533** | 5662 / 8,848 |

v6 taught us the 0.4/0.6 blend was an untuned guess — its 0.411 public
score sits *below* the TF-IDF-only OOF of 0.463, so DeBERTa was weighted
too high. v7 fixes that with a 30-prompt holdout that measures both sides
honestly and tunes the blend weight before the full retrain.

Honest limits, measured 2026-12-09: the best public work is about 0.73, and
1st place needs about that. Our local best is 0.463. The gap to 0.73 is the
transformer reader + the GLM-likelihood stage, which only run on a Kaggle GPU
— that is what the notebook is for. No number here is a promise.

## Files

- `train.csv`, `test.csv`, `sample_submission.parquet` — the competition data.
- `baseline_tfidf.py` — TF-IDF + logistic regression baseline.
- `train_pool_tfidf.py` — TF-IDF + Open Pool training (SVC, ComplementNB, style LR).
- `train_transformer.py` — transformer fine-tuning with prompt-grouped CV.
- `name-that-llm-notebook.ipynb` — the Kaggle notebook: trains the full
  ensemble on a Kaggle GPU and writes `submission.parquet` (columns `id`,
  `model` — one predicted model name per test passage).
- `open-pool/` — the Open Pool dataset (downloaded from Kaggle).
- `notebooks/` — public notebooks we read for ideas (we built our own code;
  we did not copy theirs).

## How to run the notebook on Kaggle

1. Open the competition page and click **New Notebook**.
2. Upload `name-that-llm-notebook.ipynb` (or paste its cells).
3. Add the **Open Pool dataset** as an input
   (`crtproduction/name-that-llm-open-pool`).
4. Turn on the **GPU** accelerator, then **Run All**. It trains the models
   and writes `submission.parquet` — that file is the submission.

## What limits the score

- Only 2,699 official passages for 18 very similar models. Models from the
  same family write almost the same way, so most errors are *inside* a family
  (Claude vs Claude, GPT vs GPT, GLM vs GLM).
- The public leaderboard's best is about 0.73. A score of 0.9 would mean
  beating every published result by a wide margin — we aim for it, but we
  report the real measured number, never a promise.

## Status

- Entered in the competition (rules accepted 2026-12-08).
- v6 scored: public balanced accuracy **0.411**, rank 6508 / 8,783
  (submission ref 59599431, COMPLETE 2026-12-09).
- v7 pushed 2026-12-09 ~16:30 WAT as kernel version 7 (DeBERTa-v3-large,
  holdout-tuned blend, 60k pool, batch 8 / len 256) — **COMPLETE**
  2026-12-09 20:06 UTC after 4h 38m. Holdout (30 prompts): TF-IDF-side
  0.4889, DeBERTa-large 0.4204, best blend w_deberta=0.30 → 0.5241
  (v6's w=0.60 scores only 0.4685 on the same holdout — the 0.6 weight
  really was too high). Full retrain: DeBERTa-large 2 epochs on 62,693
  rows, loss 1.8878 → 1.1712 (v6 base finished at 1.6189 — the large
  model fits the training data much better). Submitted as ref 59617828,
  **SCORED 2026-12-10 00:20 UTC: public balanced accuracy 0.533, rank
  5662 / 8,848** — up from v6's 0.411 / 6508. A second, identical
  submission (ref 59619953, same kernel v7) is still scoring; it should
  land the same number. Honest limit: the public leaderboard leader is
  now 0.835 (UC Berkeley), so 1st place needs about that, not 0.73.
