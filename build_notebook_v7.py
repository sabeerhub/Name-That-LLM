"""Builds name-that-llm-notebook.ipynb (v7) — the Kaggle GPU notebook.
v7 vs v6: DeBERTa-v3-LARGE (offline dataset), prompt-grouped holdout fold
(30 prompts) to honestly tune the TF-IDF<->DeBERTa blend weight, 60k pool
sample for the full retrain, 2 epochs.
Run: ./venv/bin/python build_notebook_v7.py  (writes name-that-llm-notebook.ipynb
in the current directory; copy it into kernel/ before pushing)
"""
import json

CELLS = []

def md(source):
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": source})

def code(source):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": source})

md("""# Name That LLM — v7: Style Fingerprints + TF-IDF + DeBERTa-v3-LARGE

**Task:** guess which of 18 AI models wrote each short passage.
**Score:** balanced accuracy (random guess ≈ 0.056, v6 scored 0.411,
best public work ≈ 0.73).

**What changed vs v6:**
1. **DeBERTa-v3-large** (436M params) instead of base, loaded offline
   from the `msabeer/deberta-v3-large-offline` dataset.
2. **Honest holdout:** 30 prompts are held out first. The TF-IDF side and
   DeBERTa are both trained WITHOUT those prompts, their holdout scores
   are measured, and the blend weight is tuned on the holdout — the
   0.4/0.6 in v6 was an untuned guess, and v6's 0.411 public score vs
   0.4634 TF-IDF-only OOF suggests DeBERTa was weighted too high.
3. **60k Open Pool sample** for the full retrain (v6 used 30k).

**Inputs needed (add them in the notebook sidebar):**
- Competition data: `name-that-llm` (train.csv, test.csv)
- Open Pool dataset: `crtproduction/name-that-llm-open-pool`
- DeBERTa weights dataset: `msabeer/deberta-v3-large-offline` (model
  files, so the notebook never downloads anything — this competition
  forbids internet access in notebooks)
- GPU accelerator ON.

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

code("""# ---- paths: competition data + Open Pool + large model (attached inputs) ----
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

# DeBERTa-v3-LARGE weights: attached as a dataset (msabeer/deberta-v3-large-offline),
# never downloaded - this competition forbids internet in notebooks.
MODEL_DIR = _find_dir("/kaggle/input/deberta-v3-large-offline",
                      "/kaggle/input/datasets/msabeer/deberta-v3-large-offline")
print("MODEL_DIR:", MODEL_DIR)
assert MODEL_DIR is not None and os.path.exists(f"{MODEL_DIR}/config.json"), "Attach the deberta-v3-large-offline dataset as an input!"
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
y = le.transform(tr["model"])
""")

code("""# ---- load + clean the Open Pool (training data only, never validation) ----
# The pool's own filters already drop rows near ANY train prompt
# (flag_near_train_prompt / flag_train_prompt_regen / max_cos_train),
# so pool rows cannot leak the held-out prompts either.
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
pool_y = le.transform(pool["model"]) if pool is not None else None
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

code("""# ---- TF-IDF side as a function, so the holdout fit and the full fit
# ---- share exactly the same code. Final blend (tuned on honest local OOF):
# ---- 0.3 SVC + 0.2 style + 0.5 sibling. NB is computed but weighted 0.
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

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

def tfidf_side(fit_texts, fit_y, fit_w, pool_n, pred_texts):
    t0 = time.time()
    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                               sublinear_tf=True, min_df=2, dtype=np.float32)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                               max_features=20000, sublinear_tf=True, min_df=3,
                               dtype=np.float32)
    Xw = word_vec.fit_transform(fit_texts)
    Xc = char_vec.fit_transform(fit_texts)
    X_fit = hstack([Xw, Xc], format="csr")
    del Xw, Xc
    gc.collect()
    X_pred = hstack([word_vec.transform(pred_texts),
                     char_vec.transform(pred_texts)], format="csr")
    print("TF-IDF built in %.0fs, shape %s" % (time.time() - t0, X_fit.shape), flush=True)

    svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
    svc.fit(X_fit, fit_y, sample_weight=fit_w)
    p_svc = _softmax(svc.decision_function(X_pred))
    print("SVC done in %.0fs" % (time.time() - t0), flush=True)
    del svc
    gc.collect()

    nb = ComplementNB(alpha=0.1)
    nb.fit(X_fit, fit_y, sample_weight=fit_w)
    del nb
    gc.collect()

    S_tr = style_features(fit_texts)
    S_pred = style_features(pred_texts)
    scaler = StandardScaler().fit(S_tr)
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(scaler.transform(S_tr), fit_y, sample_weight=fit_w)
    p_style = lr.predict_proba(scaler.transform(S_pred))
    print("style LR done in %.0fs" % (time.time() - t0), flush=True)
    del lr, scaler, S_tr, S_pred
    gc.collect()

    # sibling specialists: split each family's SVC mass inside the family
    p_sibling = np.zeros_like(p_svc)
    for _f in fams:
        _members = [i for i, c in enumerate(MODELS) if fam_idx[i] == _f]
        _mass = p_svc[:, _members].sum(axis=1)
        if len(_members) == 1:
            p_sibling[:, _members[0]] = _mass
            continue
        if pool_n > 0:
            _pm = np.isin(fit_y[:pool_n], _members)
            _om = np.isin(fit_y[pool_n:], _members)
            _Xf = vstack([X_fit[:pool_n][_pm], X_fit[pool_n:][_om]], format="csr")
            _yf = np.concatenate([fit_y[:pool_n][_pm], fit_y[pool_n:][_om]])
            _wf = np.concatenate([np.ones(_pm.sum()), np.full(_om.sum(), 3.0)])
        else:
            _om = np.isin(fit_y, _members)
            _Xf = X_fit[_om]
            _yf = fit_y[_om]
            _wf = np.ones(_om.sum())
        _local = {g: k for k, g in enumerate(_members)}
        _yl = np.array([_local[v] for v in _yf])
        _svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
        _svc.fit(_Xf, _yl, sample_weight=_wf)
        _dec = _svc.decision_function(X_pred)
        if _dec.ndim == 1:
            _dec = np.stack([-_dec, _dec], axis=1)
        _pl = _softmax(_dec)
        for _k, _g in enumerate(_members):
            p_sibling[:, _g] = _mass * _pl[:, _k]
        print("specialist done:", _f, "on", len(_yf), "rows", flush=True)
        del _svc, _Xf
        gc.collect()
    del X_fit, X_pred
    gc.collect()
    return 0.3 * p_svc + 0.2 * p_style + 0.5 * p_sibling
""")

code("""# ---- honest holdout: 30 prompts, all 18 models' answers to them ----
rng = np.random.RandomState(42)
all_prompts = tr["prompt_id"].unique()
hold_prompts = rng.choice(all_prompts, size=30, replace=False)
hold_mask = tr["prompt_id"].isin(hold_prompts)
tr_hold = tr[hold_mask].reset_index(drop=True)
tr_fit = tr[~hold_mask].reset_index(drop=True)
y_hold = le.transform(tr_hold["model"])
y_fit = le.transform(tr_fit["model"])
print("holdout prompts:", len(hold_prompts), "| hold rows:", len(tr_hold),
      "| fit rows:", len(tr_fit))

# TF-IDF side for the holdout (trained WITHOUT the held-out prompts)
if pool is not None:
    _ht = np.concatenate([pool["text"].values, tr_fit["text"].values])
    _hy = np.concatenate([pool_y, y_fit])
    _hw = np.concatenate([np.ones(len(pool)), np.full(len(tr_fit), 3.0)])
    _pn = len(pool)
else:
    _ht, _hy, _hw, _pn = tr_fit["text"].values, y_fit, np.ones(len(tr_fit)), 0
p_tfidf_hold = tfidf_side(_ht, _hy, _hw, _pn, tr_hold["text"].values)
print("TF-IDF-side holdout probs:", p_tfidf_hold.shape)
""")

code("""# ---- DeBERTa-v3-LARGE as a function, so the holdout run and the full
# ---- run share exactly the same code. Loads fp32 (v4 fix: fp16 GradScaler
# ---- unscale crash), autocast still gives the speed.
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MAX_LEN = 256
BATCH = 8  # probe: batch 16 OOMs on the 14.56GB T4 (fp32 large); batch 8 fits
LR = 2e-5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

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

def run_deberta(off_texts, off_y, pred_texts, epochs, pool_sample, save_path=None):
    if pool_sample > 0 and pool is not None:
        per = pool_sample // len(MODELS)
        parts = []
        for m, g in pool.groupby("model"):
            parts.append(g.sample(n=min(per, len(g)), random_state=42))
        pool_s = pd.concat(parts).sample(frac=1, random_state=42)
        ft_texts = np.concatenate([pool_s["text"].values, off_texts])
        ft_y = np.concatenate([le.transform(pool_s["model"]), off_y])
    else:
        ft_texts, ft_y = off_texts, off_y
    print("DeBERTa-large training rows:", len(ft_texts), "| epochs:", epochs, flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, num_labels=len(MODELS), torch_dtype=torch.float32)
    model.to(device)
    train_loader = DataLoader(TextDS(ft_texts, ft_y), batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss()
    scaler_amp = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    t0 = time.time()
    for ep in range(epochs):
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
            if (step + 1) % 200 == 0:
                print(f"ep{ep} step {step+1}/{len(train_loader)} loss {tot/nb_:.4f} ({time.time()-t0:.0f}s)", flush=True)
        print(f"epoch {ep} done, loss {tot/nb_:.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    pred_ds = TextDS(pred_texts, np.zeros(len(pred_texts), dtype=int))
    pred_loader = DataLoader(pred_ds, batch_size=32, shuffle=False, collate_fn=collate)
    probs = []
    with torch.no_grad():
        for ii, am, _ in pred_loader:
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(input_ids=ii.to(device), attention_mask=am.to(device))
            probs.append(torch.softmax(out.logits, dim=-1).cpu().numpy())
    p_out = np.concatenate(probs, axis=0)
    print("DeBERTa-large pred probs:", p_out.shape, f"({time.time()-t0:.0f}s)", flush=True)
    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return p_out
""")

code("""# ---- DeBERTa-large on the holdout (1 epoch, 30k pool sample) ----
p_deberta_hold = run_deberta(tr_fit["text"].values, y_fit,
                            tr_hold["text"].values, epochs=1, pool_sample=30000)
""")

code("""# ---- tune the blend weight on the honest holdout ----
from sklearn.metrics import balanced_accuracy_score

def _bal_acc(probs, y_true):
    return balanced_accuracy_score(y_true, probs.argmax(axis=1))

acc_tfidf = _bal_acc(p_tfidf_hold, y_hold)
acc_deberta = _bal_acc(p_deberta_hold, y_hold)
print(f"HOLDOUT balanced accuracy: TF-IDF-side {acc_tfidf:.4f} | DeBERTa-large {acc_deberta:.4f}")
best_w, best_acc = 0.0, acc_tfidf
for w in np.arange(0.0, 1.01, 0.05):
    a = _bal_acc((1 - w) * p_tfidf_hold + w * p_deberta_hold, y_hold)
    print(f"  w_deberta={w:.2f} -> holdout {a:.4f}", flush=True)
    if a > best_acc:
        best_acc, best_w = a, float(w)
BEST_W = best_w
print(f"BEST_W (DeBERTa weight) = {BEST_W:.2f} with holdout {best_acc:.4f}")
""")

code("""# ---- FULL retrain on all data, then predict the test set ----
# TF-IDF side on everything (official x3 + pool)
if pool is not None:
    _ft = np.concatenate([pool["text"].values, tr["text"].values])
    _fy = np.concatenate([pool_y, y])
    _fw = np.concatenate([np.ones(len(pool)), np.full(len(tr), 3.0)])
    _pn = len(pool)
else:
    _ft, _fy, _fw, _pn = tr["text"].values, y, np.ones(len(tr)), 0
p_tfidf = tfidf_side(_ft, _fy, _fw, _pn, te["text"].values)
print("TF-IDF-side full test probs:", p_tfidf.shape)

# DeBERTa-large full retrain: 2 epochs, 60k pool sample
p_deberta = run_deberta(tr["text"].values, y, te["text"].values,
                        epochs=2, pool_sample=60000,
                        save_path="/kaggle/working/deberta_large_finetuned.pt")
""")

code("""# ---- blend with the holdout-tuned weight + write submission.parquet ----
p_final = (1 - BEST_W) * p_tfidf + BEST_W * p_deberta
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
print(f"WROTE /kaggle/working/submission.parquet {sub.shape} with BEST_W={BEST_W:.2f}")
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
print("wrote name-that-llm-notebook.ipynb (v7) with", len(CELLS), "cells")
