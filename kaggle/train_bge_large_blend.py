"""Encode with BAAI/bge-large-en-v1.5 on GPU, fit LogReg, and evaluate 4-way blend & stacker."""

import os
import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

MODEL_NAME = "BAAI/bge-large-en-v1.5"
EMB_CACHE = "embeddings_bge_large.npz"


def get_bge_large_embeddings(train_texts: list[str], test_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if os.path.exists(EMB_CACHE):
        data = np.load(EMB_CACHE)
        if len(data["X_train"]) == len(train_texts) and len(data["X_test"]) == len(test_texts):
            print(f"Loaded cached embeddings from {EMB_CACHE}", flush=True)
            return data["X_train"], data["X_test"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Encoding with {MODEL_NAME} on {device}...", flush=True)
    model = SentenceTransformer(MODEL_NAME, device=device)
    if device == "cuda":
        model.half()
    X_train = model.encode(train_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    X_test = model.encode(test_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    np.savez_compressed(EMB_CACHE, X_train=X_train, X_test=X_test)
    return X_train, X_test


def run_logreg_cv(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, C: float) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof = np.zeros((len(y), n_classes), dtype=np.float64)
    test = np.zeros((len(X_test), n_classes), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X, y):
        clf = LogisticRegression(C=C, max_iter=2000, random_state=42)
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

    X_large, X_large_test = get_bge_large_embeddings(
        train_df["text"].astype(str).tolist(),
        test_df["text"].astype(str).tolist(),
    )
    print(f"bge-large shape: {X_large.shape}\n", flush=True)

    best_large = None
    print("bge-large C | OOF Acc | OOF Macro-F1")
    print("-" * 36)
    for C in [0.25, 0.5, 1.0, 2.0, 5.0]:
        oof_l, test_l = run_logreg_cv(X_large, y, X_large_test, C=C)
        acc = accuracy_score(y, oof_l.argmax(1))
        f1 = f1_score(y, oof_l.argmax(1), average="macro")
        print(f"{C:11.2f} | {acc:7.4f} | {f1:12.4f}", flush=True)
        if best_large is None or (f1, acc) > (best_large[0], best_large[1]):
            best_large = (f1, acc, C, oof_l, test_l)

    f1_l, acc_l, c_l, oof_large, test_large = best_large
    print(f"\n=== Best bge-large LogReg (C={c_l}) ===")
    print(f"OOF Accuracy: {acc_l:.4f} | OOF Macro-F1: {f1_l:.4f}\n", flush=True)

    # Load other 3 models on exact same 5 folds
    oof_rob = np.load("oof_distilroberta.npy")
    test_rob = np.load("test_distilroberta.npy")

    emb_small = np.load("embeddings_bge_small.npz")
    oof_small, test_small = run_logreg_cv(emb_small["X_train"], y, emb_small["X_test"], C=1.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_tf = np.zeros_like(oof_rob)
    test_tf = np.zeros_like(test_rob)
    for tr_idx, va_idx in skf.split(train_df, y):
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=50000)
        X_tr = hstack([vw.fit_transform(train_df["text"].iloc[tr_idx]), vc.fit_transform(train_df["text"].iloc[tr_idx])])
        X_va = hstack([vw.transform(train_df["text"].iloc[va_idx]), vc.transform(train_df["text"].iloc[va_idx])])
        X_te = hstack([vw.transform(test_df["text"]), vc.transform(test_df["text"])])
        clf_t = LogisticRegression(C=4.0, max_iter=2000, random_state=42)
        clf_t.fit(X_tr, y[tr_idx])
        oof_tf[va_idx] = clf_t.predict_proba(X_va)
        test_tf += clf_t.predict_proba(X_te) / 5.0

    # 4-way log-prob stacker
    eps = 1e-6
    X_log = np.hstack([np.log(m + eps) for m in (oof_rob, oof_large, oof_small, oof_tf)])
    X_log_test = np.hstack([np.log(m + eps) for m in (test_rob, test_large, test_small, test_tf)])

    best_stack = None
    print("4-Way Log-Prob Stacker:")
    print("C    | OOF Acc | OOF Macro-F1")
    print("-" * 30)
    for C in [0.02, 0.05, 0.1, 0.25, 0.5]:
        oof_s, test_s = run_logreg_cv(X_log, y, X_log_test, C=C)
        acc = accuracy_score(y, oof_s.argmax(1))
        f1 = f1_score(y, oof_s.argmax(1), average="macro")
        print(f"{C:4.2f} | {acc:7.4f} | {f1:12.4f}", flush=True)
        if best_stack is None or (f1, acc) > (best_stack[0], best_stack[1]):
            best_stack = (f1, acc, C, oof_s, test_s)

    f1_s, acc_s, c_s, oof_s, test_s = best_stack
    print(f"\n=== Best 4-Way Stacker (C={c_s}) ===")
    print(f"OOF Accuracy: {acc_s:.4f} | OOF Macro-F1: {f1_s:.4f}")
    print(classification_report(y, oof_s.argmax(1), target_names=classes, digits=4))

    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": le.inverse_transform(test_s.argmax(1))})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0
    sub.to_csv("submission_4way_stacked.csv", index=False)
    print(f"Saved submission_4way_stacked.csv ({len(sub)} rows).")


if __name__ == "__main__":
    main()
