"""Sibling specialists for Name That LLM.
Most errors are WITHIN a model family (Claude vs Claude, GPT vs GPT).
Idea: use the main SVC's probability mass per family, then a specialist
classifier trained only on that family's rows to split the mass inside it.
Final prob[model] = family_mass[family] * specialist_prob[model | family].
Single-model families (qwen, kimi) keep their full family mass.
Validated honestly: prompt-grouped 5-fold CV on official rows only.
Reuses the saved main-model OOF (oof_pool_svc.npy) for the family mass.
"""
import gc
import json
import os

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
POOL_PER_MODEL_CAP = 3000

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


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    tr = pd.read_csv("train.csv")
    le = LabelEncoder().fit(tr["model"])
    classes = list(le.classes_)
    y = le.transform(tr["model"])
    groups = tr["prompt_id"].values
    texts = tr["text"].values
    n_classes = len(classes)
    fam_of = {}
    for fam, members in FAMILIES.items():
        for m in members:
            fam_of[m] = fam

    main_oof = np.load("oof_pool_svc.npy")
    print("main SVC OOF:", round(balanced_accuracy_score(y, main_oof.argmax(axis=1)), 4), flush=True)

    df = pd.read_parquet("open-pool/ntl_open_pool.parquet")
    for col in ["flag_near_train_prompt", "flag_train_prompt_regen"]:
        if col in df.columns:
            df = df[~df[col].astype(bool)]
    if "max_cos_train" in df.columns:
        df = df[df["max_cos_train"].fillna(0) < 0.85]
    df = df[df["model"].isin(classes)]
    df = df[df["text"].str.len() > 100]
    parts = []
    for m, g in df.groupby("model"):
        if len(g) > POOL_PER_MODEL_CAP:
            g = g.sample(n=POOL_PER_MODEL_CAP, random_state=RANDOM_STATE)
        parts.append(g)
    pool = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    pool_y = le.transform(pool["model"])
    pool_texts = pool["text"].values
    print("pool:", pool.shape, flush=True)
    del df
    gc.collect()

    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                                sublinear_tf=True, min_df=2, dtype=np.float32)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                                max_features=20000, sublinear_tf=True, min_df=3,
                                dtype=np.float32)
    all_texts = np.concatenate([pool_texts, texts])
    Xw = word_vec.fit_transform(all_texts)
    del all_texts
    gc.collect()
    Xc = char_vec.fit_transform(np.concatenate([pool_texts, texts]))
    X_all = hstack([Xw, Xc], format="csr")
    del Xw, Xc, pool_texts
    gc.collect()
    n_pool = len(pool_y)
    X_pool = X_all[:n_pool]
    X_off = X_all[n_pool:]
    print("X shape:", X_all.shape, flush=True)

    # family index per class
    fam_idx = [fam_of[c] for c in classes]
    fams = sorted(set(fam_idx))
    fam_mask = {f: np.array([c == f for c in fam_idx]) for f in fams}

    oof_sib = np.zeros((len(tr), n_classes), dtype=np.float32)
    done = set()
    if os.path.exists("oof_sibling.npy"):
        oof_sib[:] = np.load("oof_sibling.npy")
    if os.path.exists("oof_sibling_done.json"):
        done = set(json.load(open("oof_sibling_done.json")))

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(texts, y, groups)):
        if fold in done:
            fold_scores.append(balanced_accuracy_score(y[va_idx], oof_sib[va_idx].argmax(axis=1)))
            continue
        print(f"\n=== fold {fold} ===", flush=True)
        # family mass from the main model's OOF probabilities
        fam_mass = np.zeros((len(va_idx), len(fams)))
        for j, f in enumerate(fams):
            fam_mass[:, j] = main_oof[va_idx][:, fam_mask[f]].sum(axis=1)
        combined = np.zeros((len(va_idx), n_classes), dtype=np.float32)
        for j, f in enumerate(fams):
            members = [i for i, c in enumerate(classes) if fam_idx[i] == f]
            if len(members) == 1:
                combined[:, members[0]] = fam_mass[:, j]
                continue
            # specialist: train on pool + official-train rows of this family
            pool_m = np.isin(pool_y, members)
            off_m = np.isin(y[tr_idx], members)
            from scipy.sparse import vstack
            X_fit = vstack([X_pool[pool_m], X_off[tr_idx][off_m]], format="csr")
            y_fit = np.concatenate([pool_y[pool_m], y[tr_idx][off_m]])
            w_fit = np.concatenate([np.ones(pool_m.sum()), np.full(off_m.sum(), 3.0)])
            # map global class index -> local 0..k-1
            local = {g: k for k, g in enumerate(members)}
            y_local = np.array([local[v] for v in y_fit])
            svc = LinearSVC(C=0.5, max_iter=3000, dual=False)
            svc.fit(X_fit, y_local, sample_weight=w_fit)
            dec = svc.decision_function(X_off[va_idx])
            if dec.ndim == 1:  # binary family (GLM): signed distance for class 1
                dec = np.stack([-dec, dec], axis=1)
            probs_local = softmax(dec)
            for k, g in enumerate(members):
                combined[:, g] = fam_mass[:, j] * probs_local[:, k]
            print(f"  family {f}: specialist trained on {len(y_fit)} rows", flush=True)
            del svc, X_fit
            gc.collect()
        oof_sib[va_idx] = combined
        sc = balanced_accuracy_score(y[va_idx], combined.argmax(axis=1))
        fold_scores.append(sc)
        print(f"fold {fold} sibling-gated: {sc:.4f}", flush=True)
        np.save("oof_sibling.npy", oof_sib)
        done.add(fold)
        json.dump(sorted(done), open("oof_sibling_done.json", "w"))

    print(f"\nSIBLING-GATED FULL OOF balanced accuracy: "
          f"{balanced_accuracy_score(y, oof_sib.argmax(axis=1)):.4f} "
          f"(folds {[f'{s:.4f}' for s in fold_scores]})")
    np.save("oof_sibling.npy", oof_sib)


if __name__ == "__main__":
    main()
