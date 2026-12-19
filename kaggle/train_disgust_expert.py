"""Add a dedicated disgust-vs-anger binary expert + balanced model to the 5-fold stacker."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def run_logreg_cv(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, C: float, class_weight=None):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof = np.zeros((len(y), n_classes), dtype=np.float64)
    test = np.zeros((len(X_test), n_classes), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X, y):
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=42)
        clf.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X[va_idx])
        test += clf.predict_proba(X_test) / 5.0
    return oof, test


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")
    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])
    classes = list(le.classes_)
    anger_idx = classes.index("anger")
    disgust_idx = classes.index("disgust")

    oof_rob = np.load("oof_distilroberta.npy")
    test_rob = np.load("test_distilroberta.npy")

    emb_large = np.load("embeddings_bge_large.npz")
    X_large = emb_large["X_train"].astype(np.float32)
    X_large_test = emb_large["X_test"].astype(np.float32)
    emb_small = np.load("embeddings_bge_small.npz")
    X_small, X_small_test = emb_small["X_train"], emb_small["X_test"]

    oof_large, test_large = run_logreg_cv(X_large, y, X_large_test, C=1.0)
    oof_large_bal, test_large_bal = run_logreg_cv(X_large, y, X_large_test, C=1.0, class_weight="balanced")
    oof_small, test_small = run_logreg_cv(X_small, y, X_small_test, C=1.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_tf = np.zeros_like(oof_rob)
    test_tf = np.zeros_like(test_rob)
    oof_dva = np.zeros((len(y), 1), dtype=np.float64)
    test_dva = np.zeros((len(test_df), 1), dtype=np.float64)

    for tr_idx, va_idx in skf.split(train_df, y):
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=50000)
        X_tr_tf = hstack([vw.fit_transform(train_df["text"].iloc[tr_idx]), vc.fit_transform(train_df["text"].iloc[tr_idx])])
        X_va_tf = hstack([vw.transform(train_df["text"].iloc[va_idx]), vc.transform(train_df["text"].iloc[va_idx])])
        X_te_tf = hstack([vw.transform(test_df["text"]), vc.transform(test_df["text"])])

        clf_t = LogisticRegression(C=4.0, max_iter=2000, random_state=42)
        clf_t.fit(X_tr_tf, y[tr_idx])
        oof_tf[va_idx] = clf_t.predict_proba(X_va_tf)
        test_tf += clf_t.predict_proba(X_te_tf) / 5.0

        # Dedicated binary disgust-vs-anger expert using bge-large + bge-small + TF-IDF
        tr_y = y[tr_idx]
        dva_mask = (tr_y == anger_idx) | (tr_y == disgust_idx)
        y_dva = (tr_y[dva_mask] == disgust_idx).astype(int)

        X_tr_comb = hstack([
            csr_matrix(X_large[tr_idx][dva_mask]),
            csr_matrix(X_small[tr_idx][dva_mask]),
            X_tr_tf[dva_mask],
        ])
        X_va_comb = hstack([csr_matrix(X_large[va_idx]), csr_matrix(X_small[va_idx]), X_va_tf])
        X_te_comb = hstack([csr_matrix(X_large_test), csr_matrix(X_small_test), X_te_tf])

        clf_dva = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
        clf_dva.fit(X_tr_comb, y_dva)
        oof_dva[va_idx, 0] = clf_dva.predict_proba(X_va_comb)[:, 1]
        test_dva[:, 0] += clf_dva.predict_proba(X_te_comb)[:, 1] / 5.0

    eps = 1e-6
    X_meta = np.hstack([
        np.log(oof_rob + eps),
        np.log(oof_large + eps),
        np.log(oof_large_bal + eps),
        np.log(oof_small + eps),
        np.log(oof_tf + eps),
        oof_dva,
    ])
    X_meta_test = np.hstack([
        np.log(test_rob + eps),
        np.log(test_large + eps),
        np.log(test_large_bal + eps),
        np.log(test_small + eps),
        np.log(test_tf + eps),
        test_dva,
    ])

    best = None
    print("Stacker + Disgust-vs-Anger Expert:")
    print("C    | OOF Acc | OOF Macro-F1 | disgust F1 | anger F1")
    print("-" * 55)
    for C in [0.05, 0.1, 0.25, 0.5, 1.0]:
        oof_s, test_s = run_logreg_cv(X_meta, y, X_meta_test, C=C)
        preds = oof_s.argmax(1)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro")
        d_f1 = f1_score(y == disgust_idx, preds == disgust_idx)
        a_f1 = f1_score(y == anger_idx, preds == anger_idx)
        print(f"{C:4.2f} | {acc:7.4f} | {f1:12.4f} | {d_f1:10.4f} | {a_f1:8.4f}")
        if best is None or (f1, acc) > (best[0], best[1]):
            best = (f1, acc, C, oof_s, test_s)

    f1_s, acc_s, c_s, oof_s, test_s = best
    print(f"\n=== Best Stacker + Expert (C={c_s}) ===")
    print(f"OOF Accuracy: {acc_s:.4f} | OOF Macro-F1: {f1_s:.4f}")
    print(classification_report(y, oof_s.argmax(1), target_names=classes, digits=4))

    if (f1_s, acc_s) > (0.6052, 0.6284):
        sub = pd.DataFrame({"post_id": test_df["post_id"], "label": le.inverse_transform(test_s.argmax(1))})
        sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
        sub = sample_sub.merge(sub, on="post_id", how="left")
        sub.to_csv("submission_expert_stacked.csv", index=False)
        print(f"Saved submission_expert_stacked.csv ({len(sub)} rows).")


if __name__ == "__main__":
    main()
