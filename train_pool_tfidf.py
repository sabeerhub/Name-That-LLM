"""TF-IDF + Open Pool training for Name That LLM (memory-efficient v3).
Key memory fixes vs v2: char n-grams capped at 20k features, ngram (3,4),
min_df=3; hstack(format='csr') to avoid extra copies; pool cap 3000/model;
explicit del + gc after every big temporary. Checkpoints OOF per fold.
Honest validation: prompt-grouped 5-fold CV measured ONLY on official rows.
Vectorizers fit once on pool + official text (vocabulary only, no labels).
"""
import gc
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
POOL_PER_MODEL_CAP = 3000


def style_features(texts):
    rows = []
    for t in texts:
        words = t.split()
        n = max(len(words), 1)
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        chars = len(t)
        rows.append([
            t.count("\u2014") / n * 100, t.count("\u2013") / n * 100,
            t.count(":") / n * 100, t.count(";") / n * 100,
            t.count(",") / n * 100, t.count(".") / n * 100,
            t.count("!") / n * 100, t.count("?") / n * 100,
            t.count("'") / n * 100, t.count("\u2019") / n * 100,
            t.count("\u201c") / n * 100, t.count("\u201d") / n * 100,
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


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_pool(le):
    df = pd.read_parquet("open-pool/ntl_open_pool.parquet")
    print("pool raw:", df.shape, flush=True)
    for col in ["flag_near_train_prompt", "flag_train_prompt_regen"]:
        if col in df.columns:
            df = df[~df[col].astype(bool)]
    if "max_cos_train" in df.columns:
        df = df[df["max_cos_train"].fillna(0) < 0.85]
    df = df[df["model"].isin(le.classes_)]
    df = df[df["text"].str.len() > 100]
    parts = []
    for m, g in df.groupby("model"):
        if len(g) > POOL_PER_MODEL_CAP:
            g = g.sample(n=POOL_PER_MODEL_CAP, random_state=RANDOM_STATE)
        parts.append(g)
    df = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print("pool filtered:", df.shape, flush=True)
    return df


def main():
    tr = pd.read_csv("train.csv")
    le = LabelEncoder().fit(tr["model"])
    y = le.transform(tr["model"])
    groups = tr["prompt_id"].values
    texts = tr["text"].values
    n_classes = len(le.classes_)

    pool = load_pool(le)
    pool_y = le.transform(pool["model"])
    pool_texts = pool["text"].values
    del pool
    gc.collect()

    print("fitting vectorizers on", len(pool_texts) + len(texts), "texts...", flush=True)
    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                                sublinear_tf=True, min_df=2, dtype=np.float32)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                                max_features=20000, sublinear_tf=True, min_df=3,
                                dtype=np.float32)
    all_texts = np.concatenate([pool_texts, texts])
    Xw_all = word_vec.fit_transform(all_texts)
    del all_texts
    gc.collect()
    Xc_all = char_vec.fit_transform(np.concatenate([pool_texts, texts]))
    X_all = hstack([Xw_all, Xc_all], format="csr")
    del Xw_all, Xc_all, pool_texts
    gc.collect()
    n_pool = len(pool_y)
    X_pool = X_all[:n_pool]
    X_off = X_all[n_pool:]
    print("X shape:", X_all.shape, flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_svc = np.zeros((len(tr), n_classes), dtype=np.float32)
    oof_nb = np.zeros((len(tr), n_classes), dtype=np.float32)
    oof_style = np.zeros((len(tr), n_classes), dtype=np.float32)
    done_folds = set()
    for name, arr in [("svc", oof_svc), ("nb", oof_nb), ("style", oof_style)]:
        p = f"oof_pool_{name}.npy"
        if os.path.exists(p):
            saved = np.load(p)
            if saved.shape == arr.shape:
                arr[:] = saved
    if os.path.exists("oof_pool_done.json"):
        done_folds = set(json.load(open("oof_pool_done.json")))
        print("resuming, done folds:", sorted(done_folds), flush=True)
    fold_scores = {"svc": [], "nb": [], "style": []}

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(texts, y, groups)):
        if fold in done_folds:
            for name, oof in [("svc", oof_svc), ("nb", oof_nb), ("style", oof_style)]:
                fold_scores[name].append(
                    balanced_accuracy_score(y[va_idx], oof[va_idx].argmax(axis=1)))
            continue
        print(f"\n=== fold {fold} ===", flush=True)
        X_fit = vstack([X_pool, X_off[tr_idx]], format="csr")
        y_fit = np.concatenate([pool_y, y[tr_idx]])
        sample_weight = np.concatenate([np.ones(n_pool), np.full(len(tr_idx), 3.0)])
        X_va = X_off[va_idx]

        svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
        svc.fit(X_fit, y_fit, sample_weight=sample_weight)
        oof_svc[va_idx] = softmax(svc.decision_function(X_va))
        sc = balanced_accuracy_score(y[va_idx], oof_svc[va_idx].argmax(axis=1))
        fold_scores["svc"].append(sc)
        print(f"fold {fold} SVC+pool: {sc:.4f}", flush=True)
        del svc
        gc.collect()

        nb = ComplementNB(alpha=0.1)
        nb.fit(X_fit, y_fit, sample_weight=sample_weight)
        oof_nb[va_idx] = nb.predict_proba(X_va)
        sc = balanced_accuracy_score(y[va_idx], oof_nb[va_idx].argmax(axis=1))
        fold_scores["nb"].append(sc)
        print(f"fold {fold} ComplementNB+pool: {sc:.4f}", flush=True)
        del nb, X_fit
        gc.collect()

        # style model trained on OFFICIAL rows only (pool style adds little)
        S_tr_off = style_features(texts[tr_idx])
        S_va = style_features(texts[va_idx])
        scaler = StandardScaler().fit(S_tr_off)
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(scaler.transform(S_tr_off), y[tr_idx])
        oof_style[va_idx] = lr.predict_proba(scaler.transform(S_va))
        sc = balanced_accuracy_score(y[va_idx], oof_style[va_idx].argmax(axis=1))
        fold_scores["style"].append(sc)
        print(f"fold {fold} style-LR (official only): {sc:.4f}", flush=True)
        del lr, scaler, S_tr_off, S_va
        gc.collect()

        for name, oof in [("svc", oof_svc), ("nb", oof_nb), ("style", oof_style)]:
            np.save(f"oof_pool_{name}.npy", oof)
        done_folds.add(fold)
        json.dump(sorted(done_folds), open("oof_pool_done.json", "w"))
        print(f"fold {fold} checkpoint saved", flush=True)

    for name, oof in [("svc", oof_svc), ("nb", oof_nb), ("style", oof_style)]:
        print(f"{name} FULL OOF balanced accuracy: "
              f"{balanced_accuracy_score(y, oof.argmax(axis=1)):.4f} "
              f"(folds {[f'{s:.4f}' for s in fold_scores[name]]})")
        np.save(f"oof_pool_{name}.npy", oof)
    blend = (oof_svc + oof_nb + oof_style) / 3
    print(f"BLEND svc+nb+style FULL OOF balanced accuracy: "
          f"{balanced_accuracy_score(y, blend.argmax(axis=1)):.4f}")
    np.save("oof_pool_blend3.npy", blend)


if __name__ == "__main__":
    main()
