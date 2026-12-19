"""Leak-free 5-fold OOF stacking and cross-validated per-class multiplier tuning."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def get_base_predictions(train_df: pd.DataFrame, test_df: pd.DataFrame, y: np.ndarray):
    oof_rob = np.load("oof_distilroberta.npy")
    test_rob = np.load("test_distilroberta.npy")

    emb = np.load("embeddings_bge_small.npz")
    X_emb, X_emb_test = emb["X_train"], emb["X_test"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_emb = np.zeros((len(y), n_classes), dtype=np.float64)
    test_emb = np.zeros((len(test_df), n_classes), dtype=np.float64)
    oof_tf = np.zeros((len(y), n_classes), dtype=np.float64)
    test_tf = np.zeros((len(test_df), n_classes), dtype=np.float64)

    for tr_idx, va_idx in skf.split(train_df, y):
        clf_e = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        clf_e.fit(X_emb[tr_idx], y[tr_idx])
        oof_emb[va_idx] = clf_e.predict_proba(X_emb[va_idx])
        test_emb += clf_e.predict_proba(X_emb_test) / 5.0

        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=50000)
        X_tr = hstack([vw.fit_transform(train_df["text"].iloc[tr_idx]), vc.fit_transform(train_df["text"].iloc[tr_idx])])
        X_va = hstack([vw.transform(train_df["text"].iloc[va_idx]), vc.transform(train_df["text"].iloc[va_idx])])
        X_te = hstack([vw.transform(test_df["text"]), vc.transform(test_df["text"])])
        clf_t = LogisticRegression(C=4.0, max_iter=2000, random_state=42)
        clf_t.fit(X_tr, y[tr_idx])
        oof_tf[va_idx] = clf_t.predict_proba(X_va)
        test_tf += clf_t.predict_proba(X_te) / 5.0

    return oof_rob, test_rob, oof_emb, test_emb, oof_tf, test_tf


def fit_stacker(X_meta: np.ndarray, X_meta_test: np.ndarray, y: np.ndarray, C: float):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_stack = np.zeros((len(y), n_classes), dtype=np.float64)
    test_stack = np.zeros((len(X_meta_test), n_classes), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X_meta, y):
        meta = LogisticRegression(C=C, max_iter=2000, random_state=42)
        meta.fit(X_meta[tr_idx], y[tr_idx])
        oof_stack[va_idx] = meta.predict_proba(X_meta[va_idx])
        test_stack += meta.predict_proba(X_meta_test) / 5.0

    return oof_stack, test_stack


def optimize_multipliers(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Coordinate search for per-class multipliers maximizing Macro-F1."""
    n_classes = probs.shape[1]
    mult = np.ones(n_classes, dtype=np.float64)
    best_f1 = f1_score(y, probs.argmax(axis=1), average="macro")

    for _ in range(3):
        for c in range(n_classes):
            best_m = mult[c]
            for cand in np.linspace(0.5, 2.0, 31):
                trial = mult.copy()
                trial[c] = cand
                f1 = f1_score(y, (probs * trial).argmax(axis=1), average="macro")
                if f1 > best_f1:
                    best_f1 = f1
                    best_m = cand
            mult[c] = best_m
    return mult


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")
    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])
    classes = list(le.classes_)

    oof_rob, test_rob, oof_emb, test_emb, oof_tf, test_tf = get_base_predictions(train_df, test_df, y)

    X_raw = np.hstack([oof_rob, oof_emb, oof_tf])
    X_raw_test = np.hstack([test_rob, test_emb, test_tf])

    eps = 1e-6
    X_log = np.hstack([np.log(oof_rob + eps), np.log(oof_emb + eps), np.log(oof_tf + eps)])
    X_log_test = np.hstack([np.log(test_rob + eps), np.log(test_emb + eps), np.log(test_tf + eps)])

    best = None
    print("Feature | C    | OOF Acc | OOF Macro-F1")
    print("-" * 40)
    for feat_name, X_m, X_mt in [("probs", X_raw, X_raw_test), ("log-p", X_log, X_log_test)]:
        for C in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
            oof_s, test_s = fit_stacker(X_m, X_mt, y, C=C)
            acc = accuracy_score(y, oof_s.argmax(axis=1))
            f1 = f1_score(y, oof_s.argmax(axis=1), average="macro")
            print(f"{feat_name:7s} | {C:4.2f} | {acc:7.4f} | {f1:12.4f}")
            cand = (f1, acc, feat_name, C, oof_s, test_s)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand

    best_f1, best_acc, best_feat, best_c, best_oof, best_test = best
    print(f"\n=== Best Stacker ({best_feat}, C={best_c}) ===")
    print(f"OOF Accuracy: {best_acc:.4f} | OOF Macro-F1: {best_f1:.4f}")
    print(classification_report(y, best_oof.argmax(axis=1), target_names=classes, digits=4))

    # Cross-validated per-class multiplier tuning on the stacked OOF probabilities
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_tuned_preds = np.zeros(len(y), dtype=np.int64)
    fold_mults = []
    for tr_idx, va_idx in skf.split(best_oof, y):
        m = optimize_multipliers(best_oof[tr_idx], y[tr_idx])
        fold_mults.append(m)
        oof_tuned_preds[va_idx] = (best_oof[va_idx] * m).argmax(axis=1)

    tuned_acc = accuracy_score(y, oof_tuned_preds)
    tuned_f1 = f1_score(y, oof_tuned_preds, average="macro")
    mean_mult = np.mean(fold_mults, axis=0)

    print("=== Stacker + CV Multiplier Tuning ===")
    print("Mean class multipliers:", {c: round(float(m), 3) for c, m in zip(classes, mean_mult)})
    print(f"OOF Accuracy: {tuned_acc:.4f} | OOF Macro-F1: {tuned_f1:.4f}")
    print(classification_report(y, oof_tuned_preds, target_names=classes, digits=4))

    # Save whichever has higher Macro-F1 (stacker vs stacker+multipliers)
    if tuned_f1 > best_f1:
        final_preds = le.inverse_transform((best_test * mean_mult).argmax(axis=1))
        chosen = "stacker + multipliers"
    else:
        final_preds = le.inverse_transform(best_test.argmax(axis=1))
        chosen = "stacker (unadjusted)"

    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": final_preds})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0, "Missing predictions in submission!"
    sub.to_csv("submission_stacked.csv", index=False)
    print(f"Saved submission_stacked.csv using '{chosen}' ({len(sub)} rows).")


if __name__ == "__main__":
    main()
