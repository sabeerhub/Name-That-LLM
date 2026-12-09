"""Prompt-centering test for Name That LLM (official data only, fast).
Idea (from public notebooks): raw TF-IDF mixes TOPIC (the prompt) with STYLE
(the author). Project TF-IDF to 192 dense SVD components, then subtract each
prompt's mean vector - the topic - leaving mostly the author's style.
Validation rows are centered using their OWN prompt cluster (no labels used),
exactly as the test set would be. Honest CV: StratifiedGroupKFold by prompt.
Compares: plain TF-IDF LogReg vs SVD + centering + LogReg.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

RANDOM_STATE = 42


def center_by_prompt(X, prompt_ids):
    """Subtract the mean vector of each prompt group (in place on a copy)."""
    Xc = X.copy()
    for p in np.unique(prompt_ids):
        mask = prompt_ids == p
        if mask.sum() > 1:
            Xc[mask] -= Xc[mask].mean(axis=0, keepdims=True)
    return Xc


def main():
    tr = pd.read_csv("train.csv")
    le = LabelEncoder().fit(tr["model"])
    y = le.transform(tr["model"])
    groups = tr["prompt_id"].values
    texts = tr["text"].values

    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                                sublinear_tf=True, min_df=2)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                max_features=40000, sublinear_tf=True, min_df=2)
    from scipy.sparse import hstack
    X = hstack([word_vec.fit_transform(texts),
                char_vec.fit_transform(texts)]).tocsr()
    print("X shape:", X.shape, flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    plain_scores, center_scores = [], []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(texts, y, groups)):
        # plain: LogReg on TF-IDF (same as baseline, for a fair comparison)
        clf = LogisticRegression(C=4.0, max_iter=1000, solver="lbfgs")
        clf.fit(X[tr_idx], y[tr_idx])
        plain = balanced_accuracy_score(y[va_idx], clf.predict(X[va_idx]))
        plain_scores.append(plain)

        # centered: SVD-192 fitted on TRAIN rows only, then center by prompt
        svd = TruncatedSVD(n_components=192, random_state=RANDOM_STATE)
        Z_tr = svd.fit_transform(X[tr_idx])
        Z_va = svd.transform(X[va_idx])
        Z_tr_c = center_by_prompt(Z_tr, groups[tr_idx])
        Z_va_c = center_by_prompt(Z_va, groups[va_idx])
        scaler = StandardScaler().fit(Z_tr_c)
        clf2 = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        clf2.fit(scaler.transform(Z_tr_c), y[tr_idx])
        centered = balanced_accuracy_score(y[va_idx], clf2.predict(scaler.transform(Z_va_c)))
        center_scores.append(centered)
        print(f"fold {fold}: plain TF-IDF LogReg={plain:.4f} | SVD192+center={centered:.4f}", flush=True)

    print(f"\nplain mean: {np.mean(plain_scores):.4f} {['%.4f' % s for s in plain_scores]}")
    print(f"centered mean: {np.mean(center_scores):.4f} {['%.4f' % s for s in center_scores]}")


if __name__ == "__main__":
    main()
