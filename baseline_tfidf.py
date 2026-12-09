"""TF-IDF + LogisticRegression baseline for Name That LLM.
Honest CV: StratifiedGroupKFold by prompt_id (test prompts are unseen),
so no prompt content leaks across folds. Metric: balanced accuracy.
"""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 42

def main():
    tr = pd.read_csv("train.csv")
    le = LabelEncoder().fit(tr["model"])
    y = le.transform(tr["model"])
    groups = tr["prompt_id"].values
    X_text = tr["text"].values

    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=60000,
                                sublinear_tf=True, min_df=2)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                max_features=60000, sublinear_tf=True, min_df=2)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(tr), dtype=int)
    oof_proba = np.zeros((len(tr), len(le.classes_)))
    fold_scores = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_text, y, groups)):
        Xw_tr = word_vec.fit_transform(X_text[tr_idx])
        Xc_tr = char_vec.fit_transform(X_text[tr_idx])
        X_tr = hstack([Xw_tr, Xc_tr]).tocsr()
        Xw_va = word_vec.transform(X_text[va_idx])
        Xc_va = char_vec.transform(X_text[va_idx])
        X_va = hstack([Xw_va, Xc_va]).tocsr()
        clf = LogisticRegression(C=4.0, max_iter=1000,
                                 solver="lbfgs", n_jobs=4)
        clf.fit(X_tr, y[tr_idx])
        pred = clf.predict(X_va)
        oof[va_idx] = pred
        oof_proba[va_idx] = clf.predict_proba(X_va)
        sc = balanced_accuracy_score(y[va_idx], pred)
        fold_scores.append(sc)
        print(f"fold {fold}: balanced_acc={sc:.4f}", flush=True)

    overall = balanced_accuracy_score(y, oof)
    print(f"\nTF-IDF word+char + LogReg (C=4) OOF balanced accuracy: {overall:.4f}")
    print("fold scores:", [f"{s:.4f}" for s in fold_scores])
    print("chance level:", 1 / len(le.classes_))
    # per-class accuracy
    per_class = {}
    for i, c in enumerate(le.classes_):
        mask = y == i
        per_class[c] = round(float((oof[mask] == i).mean()), 3)
    print("per-class accuracy:", per_class)
    np.save("oof_tfidf_proba.npy", oof_proba)
    np.save("oof_tfidf_pred.npy", oof)
    print("saved oof_tfidf_proba.npy / oof_tfidf_pred.npy")

if __name__ == "__main__":
    main()
