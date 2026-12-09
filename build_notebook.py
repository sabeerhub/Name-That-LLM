"""Builds name-that-llm-notebook.ipynb — the Kaggle GPU notebook.
Run: ./venv/bin/python build_notebook.py
The notebook trains the full ensemble on a Kaggle GPU and writes submission.parquet.
"""
import json

CELLS = []

def md(source):
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": source})

def code(source):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": source})

md("""# Name That LLM — Style Fingerprints + TF-IDF + DeBERTa Ensemble

**Task:** guess which of 18 AI models wrote each short passage.
**Score:** balanced accuracy (random guess ≈ 0.056, best public work ≈ 0.73).

**What this notebook does, in simple words:**
1. **TF-IDF models** — count words and character patterns (punctuation habits
   are a strong fingerprint: Gemini almost never uses an em dash, Claude/GLM
   use it all the time). Trained on the official 2,699 passages plus the
   community **Open Pool** (300k+ extra passages from the same 18 models).
2. **Style features** — a small model that only counts habits (em dashes,
   colons, semicolons, curly quotes, word length, sentence length...).
3. **Sibling specialists** — most errors are inside one family (Claude vs
   Claude). A specialist classifier per family splits that family's share.
4. **DeBERTa-v3-base** — a transformer that reads the whole passage and learns
   the style itself. This is the part that separates models *inside* one
   family (Claude vs Claude), where counting punctuation fails.
5. **Blend** — the TF-IDF side (0.3 SVC + 0.2 style + 0.5 sibling, tuned on
   honest OOF) blended 0.4 / 0.6 with DeBERTa.

**Inputs needed (add them in the notebook sidebar):**
- Competition data: `name-that-llm` (train.csv, test.csv)
- Open Pool dataset: `crtproduction/name-that-llm-open-pool`
- DeBERTa weights dataset: `msabeer/deberta-v3-base-offline` (the model
  files, so the notebook never downloads anything — this competition
  forbids internet access in notebooks)
- GPU accelerator ON (this notebook needs it for step 3).

**Output:** `/kaggle/working/submission.parquet` with columns `id`, `model`.
""")

code("""import os, gc, re, json, math, time, warnings
warnings.filterwarnings("ignore")
# Offline: this competition forbids internet in notebooks, so nothing may
# be downloaded at run time (model weights come from an attached dataset).
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import pandas as pd
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
""")

code("""# ---- paths: competition data + Open Pool (attached as inputs) ----
# API-pushed kernels mount competition data under /kaggle/input/competitions/<name>
# and datasets under /kaggle/input/datasets/<owner>/<slug>; the web editor uses
# the flat /kaggle/input/<name> layout. Try every layout, fail loudly if none fit.
def _find_dir(*cands):
    for c in cands:
        if os.path.isdir(c):
            return c
    return None

print("input root:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else "NO /kaggle/input")
COMP = _find_dir("/kaggle/input/name-that-llm",
                 "/kaggle/input/competitions/name-that-llm")
POOL = _find_dir("/kaggle/input/name-that-llm-open-pool",
                 "/kaggle/input/datasets/crtproduction/name-that-llm-open-pool")
print("COMP:", COMP, "| POOL:", POOL)
assert COMP is not None and os.path.exists(f"{COMP}/train.csv"), "Attach the competition data as an input!"
print("competition files:", os.listdir(COMP))
print("open pool attached:", POOL is not None and os.path.exists(f"{POOL}/ntl_open_pool.parquet"))
if POOL is not None and os.path.exists(f"{POOL}/ntl_open_pool.parquet"):
    print("open pool files:", os.listdir(POOL))

# DeBERTa weights: attached as a dataset (msabeer/deberta-v3-base-offline),
# never downloaded - this competition forbids internet in notebooks.
MODEL_DIR = _find_dir("/kaggle/input/deberta-v3-base-offline",
                      "/kaggle/input/datasets/msabeer/deberta-v3-base-offline")
print("MODEL_DIR:", MODEL_DIR)
assert MODEL_DIR is not None and os.path.exists(f"{MODEL_DIR}/config.json"), "Attach the deberta-v3-base-offline dataset as an input!"
print("model files:", os.listdir(MODEL_DIR))
""")

code("""# ---- load official data ----
tr = pd.read_csv(f"{COMP}/train.csv")
te = pd.read_csv(f"{COMP}/test.csv")
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder().fit(tr["model"])
MODELS = list(le.classes_)
print("train:", tr.shape, "| test:", te.shape, "| models:", len(MODELS))
print(tr["model"].value_counts().to_string())
""")

code("""# ---- load + clean the Open Pool (training data only, never validation) ----
POOL_CAP_PER_MODEL = 8000
pool = None
pool_path = f"{POOL}/ntl_open_pool.parquet"
if os.path.exists(pool_path):
    pool = pd.read_parquet(pool_path)
    print("pool raw:", pool.shape)
    for col in ["flag_near_train_prompt", "flag_train_prompt_regen"]:
        if col in pool.columns:
            pool = pool[~pool[col].astype(bool)]
    if "max_cos_train" in pool.columns:
        pool = pool[pool["max_cos_train"].fillna(0) < 0.85]
    pool = pool[pool["model"].isin(MODELS)]
    pool = pool[pool["text"].str.len() > 100]
    parts = []
    for m, g in pool.groupby("model"):
        if len(g) > POOL_CAP_PER_MODEL:
            g = g.sample(n=POOL_CAP_PER_MODEL, random_state=42)
        parts.append(g)
    pool = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    print("pool filtered:", pool.shape)
    print(pool["model"].value_counts().to_string())
else:
    print("WARNING: Open Pool not attached - training on official data only.")
""")

code("""# ---- style features (same ones used in our local experiments) ----
def style_features(texts):
    rows = []
    for t in texts:
        words = t.split()
        n = max(len(words), 1)
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        chars = len(t)
        rows.append([
            t.count("\\u2014") / n * 100, t.count("\\u2013") / n * 100,
            t.count(":") / n * 100, t.count(";") / n * 100,
            t.count(",") / n * 100, t.count(".") / n * 100,
            t.count("!") / n * 100, t.count("?") / n * 100,
            t.count("'") / n * 100, t.count("\\u2019") / n * 100,
            t.count("\\u201c") / n * 100, t.count("\\u201d") / n * 100,
            t.count("(") / n * 100, t.count(")") / n * 100,
            sum(len(w) for w in words) / n,
            n, len(sents), n / max(len(sents), 1),
            chars / n,
            sum(1 for w in words if w[0].isupper()) / n * 100 if words else 0,
            sum(1 for c in t if c.isdigit()) / max(chars, 1) * 100,
            sum(1 for w in words if w.isupper() and len(w) > 1) / n * 100,
            t.count(" and ") / n * 100, t.count(" but ") / n * 100,
            t.count(" however ") / n * 100, t.count(" moreover ") / n * 100,
            t.count(" indeed ") / n * 100, t.count(" thus ") / n * 100,
        ])
    return np.array(rows, dtype=np.float32)
""")

code("""# ---- Stage 1: TF-IDF ensemble (SVC + ComplementNB + style LR) ----
# Trained on official rows (weight x3) + Open Pool. Predicts test probabilities.
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

y = le.transform(tr["model"])
if pool is not None:
    pool_y = le.transform(pool["model"])
    train_texts = np.concatenate([pool["text"].values, tr["text"].values])
    y_fit = np.concatenate([pool_y, y])
    w_fit = np.concatenate([np.ones(len(pool)), np.full(len(tr), 3.0)])
else:
    train_texts = tr["text"].values
    y_fit = y
    w_fit = np.ones(len(tr))

t0 = time.time()
word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                           sublinear_tf=True, min_df=2, dtype=np.float32)
char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                           max_features=20000, sublinear_tf=True, min_df=3,
                           dtype=np.float32)
Xw = word_vec.fit_transform(train_texts)
Xc = char_vec.fit_transform(train_texts)
from scipy.sparse import hstack as _hs
X_fit = _hs([Xw, Xc], format="csr")
del Xw, Xc
gc.collect()
X_te = _hs([word_vec.transform(te["text"].values),
            char_vec.transform(te["text"].values)], format="csr")
print("TF-IDF built in %.0fs, shape %s" % (time.time() - t0, X_fit.shape))

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
svc.fit(X_fit, y_fit, sample_weight=w_fit)
p_svc = softmax(svc.decision_function(X_te))
print("SVC done in %.0fs" % (time.time() - t0))
del svc
gc.collect()

nb = ComplementNB(alpha=0.1)
nb.fit(X_fit, y_fit, sample_weight=w_fit)
p_nb = nb.predict_proba(X_te)
print("NB done in %.0fs" % (time.time() - t0))
del nb
gc.collect()

S_tr = style_features(train_texts)
S_te = style_features(te["text"].values)
scaler = StandardScaler().fit(S_tr)
lr = LogisticRegression(C=1.0, max_iter=1000)
lr.fit(scaler.transform(S_tr), y_fit, sample_weight=w_fit)
p_style = lr.predict_proba(scaler.transform(S_te))
print("style LR done in %.0fs" % (time.time() - t0))
del lr, scaler, S_tr, S_te
gc.collect()

# p_tfidf is computed in the next cell (sibling stage), not here.
print("TF-IDF ensemble test probs:", p_svc.shape, p_nb.shape, p_style.shape)
""")

code("""# ---- Stage 1b: sibling specialists (within-family classifiers) ----
# Most errors are WITHIN a family (Claude vs Claude, GPT vs GPT).
# We take each family's probability mass from the main SVC, then split it
# inside the family with a specialist trained only on that family's rows.
# Final TF-IDF-side blend (tuned on honest OOF): 0.3 SVC + 0.2 style + 0.5 sibling.
FAMILIES = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
               "claude-opus-5", "claude-sonnet-5"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash",
               "gemini-3.7-flash", "gemini-3.8-flash"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "qwen": ["qwen3.8-max"],
    "kimi": ["kimi-k3"],
}
fam_of = {}
for _fam, _members in FAMILIES.items():
    for _m in _members:
        fam_of[_m] = _fam
fam_idx = [fam_of[c] for c in MODELS]
fams = sorted(set(fam_idx))

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

p_sibling = np.zeros_like(p_svc)
for _f in fams:
    _members = [i for i, c in enumerate(MODELS) if fam_idx[i] == _f]
    _mass = p_svc[:, _members].sum(axis=1)
    if len(_members) == 1:
        p_sibling[:, _members[0]] = _mass
        continue
    if pool is not None:
        _pm = np.isin(pool_y, _members)
        _om = np.isin(y, _members)
        from scipy.sparse import vstack as _vs
        _Xf = _vs([X_fit[:len(pool_y)][_pm], X_fit[len(pool_y):][_om]], format="csr")
        _yf = np.concatenate([pool_y[_pm], y[_om]])
        _wf = np.concatenate([np.ones(_pm.sum()), np.full(_om.sum(), 3.0)])
    else:
        _om = np.isin(y, _members)
        _Xf = X_fit[_om]
        _yf = y[_om]
        _wf = np.ones(_om.sum())
    _local = {g: k for k, g in enumerate(_members)}
    _yl = np.array([_local[v] for v in _yf])
    _svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
    _svc.fit(_Xf, _yl, sample_weight=_wf)
    _dec = _svc.decision_function(X_te)
    if _dec.ndim == 1:
        _dec = np.stack([-_dec, _dec], axis=1)
    _pl = _softmax(_dec)
    for _k, _g in enumerate(_members):
        p_sibling[:, _g] = _mass * _pl[:, _k]
    print("specialist done:", _f, "on", len(_yf), "rows")
    del _svc, _Xf
    gc.collect()

p_tfidf = 0.3 * p_svc + 0.2 * p_style + 0.5 * p_sibling
print("TF-IDF-side final blend test probs:", p_tfidf.shape)
""")

code("""# ---- Stage 2: DeBERTa-v3-base fine-tune (GPU) ----
# Trains on official + a stratified Open Pool sample (30k rows), 2 epochs.
# If the pool is missing, trains on official data only.
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = MODEL_DIR  # local dataset path (offline - no HuggingFace download)
MAX_LEN = 256
BATCH = 16
EPOCHS = 2
LR = 2e-5
POOL_SAMPLE = 30000 if pool is not None else 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

if POOL_SAMPLE > 0:
    per = POOL_SAMPLE // len(MODELS)
    parts = []
    for m, g in pool.groupby("model"):
        parts.append(g.sample(n=min(per, len(g)), random_state=42))
    pool_s = pd.concat(parts).sample(frac=1, random_state=42)
    ft_texts = np.concatenate([pool_s["text"].values, tr["text"].values])
    ft_y = np.concatenate([le.transform(pool_s["model"]), y])
    print("transformer training rows:", len(ft_texts))
else:
    ft_texts, ft_y = tr["text"].values, y

class TextDS(Dataset):
    def __init__(self, texts, labels):
        self.enc = tok(list(texts), truncation=True, max_length=MAX_LEN, padding=False)
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "label": int(self.labels[i])}

def collate(batch):
    ml = max(len(b["input_ids"]) for b in batch)
    ii, am, lb = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        ii.append(b["input_ids"] + [pad_id] * (ml - n))
        am.append(b["attention_mask"] + [0] * (ml - n))
        lb.append(b["label"])
    return torch.tensor(ii), torch.tensor(am), torch.tensor(lb)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(MODELS), torch_dtype=torch.float32)
# NOTE (v4 fix): v3 crashed in GradScaler.unscale_ with
# "ValueError: Attempting to unscale FP16 gradients" - the checkpoint loads
# some weights in fp16, so the scaler refuses to unscale. Loading in float32
# keeps params fp32 (autocast still gives the fp16 speed) and is the standard
# AMP setup, so unscale_ works.
model.to(device)
train_loader = DataLoader(TextDS(ft_texts, ft_y), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
loss_fn = nn.CrossEntropyLoss()
scaler_amp = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    tot, nb_ = 0.0, 0
    for step, (ii, am, lb) in enumerate(train_loader):
        ii, am, lb = ii.to(device), am.to(device), lb.to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out = model(input_ids=ii, attention_mask=am)
            loss = loss_fn(out.logits, lb)
        scaler_amp.scale(loss).backward()
        scaler_amp.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler_amp.step(opt)
        scaler_amp.update()
        sched.step()
        opt.zero_grad()
        tot += loss.item(); nb_ += 1
        if (step + 1) % 100 == 0:
            print(f"ep{ep} step {step+1}/{len(train_loader)} loss {tot/nb_:.4f} ({time.time()-t0:.0f}s)", flush=True)
    print(f"epoch {ep} done, loss {tot/nb_:.4f} ({time.time()-t0:.0f}s)", flush=True)

model.eval()
test_ds = TextDS(te["text"].values, np.zeros(len(te), dtype=int))
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate)
probs = []
with torch.no_grad():
    for ii, am, _ in test_loader:
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out = model(input_ids=ii.to(device), attention_mask=am.to(device))
        probs.append(torch.softmax(out.logits, dim=-1).cpu().numpy())
p_deberta = np.concatenate(probs, axis=0)
print("DeBERTa test probs:", p_deberta.shape, f"({time.time()-t0:.0f}s)")
torch.save(model.state_dict(), "/kaggle/working/deberta_finetuned.pt")
del model
gc.collect()
torch.cuda.empty_cache()
""")

code("""# ---- Stage 3: blend + write submission.parquet ----
# TF-IDF side (local OOF 0.463) + DeBERTa (reads whole text, separates
# siblings inside a family). Fixed 0.4 / 0.6 blend - the transformer carries
# the harder within-family signal; re-tune on OOF if you re-run locally.
p_final = 0.4 * p_tfidf + 0.6 * p_deberta
pred_idx = p_final.argmax(axis=1)
pred_labels = le.inverse_transform(pred_idx)
sub = pd.DataFrame({"id": te["id"].values, "model": pred_labels})
print(sub.head(10).to_string())
print("pred distribution:")
print(sub["model"].value_counts().to_string())
assert list(sub.columns) == ["id", "model"]
assert len(sub) == len(te) and sub["model"].isin(MODELS).all()
assert sub["id"].is_unique
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
print("WROTE /kaggle/working/submission.parquet", sub.shape)
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("name-that-llm-notebook.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote name-that-llm-notebook.ipynb with", len(CELLS), "cells")
