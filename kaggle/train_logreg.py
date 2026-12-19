"""LogisticRegression on cached frozen sentence embeddings with 5-fold StratifiedKFold CV."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    C: float,
    class_weight: str | None,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test), n_classes), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X, y):
        clf = LogisticRegression(
            C=C,
            class_weight=class_weight,
            max_iter=2000,
            random_state=42,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])
        test_probs += clf.predict_proba(X_test) / n_splits

    return oof_probs, test_probs


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")
    emb = np.load("embeddings_bge_small.npz")
    X_train, X_test = emb["X_train"], emb["X_test"]

    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])

    best = None  # (macro_f1, acc, cw_name, C, oof_probs, test_probs)
    print("cw         | C    | OOF Acc | OOF Macro-F1")
    print("-" * 44)
    for cw_name, cw in [("unweighted", None), ("balanced", "balanced")]:
        for C in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
            oof_probs, test_probs = run_cv(X_train, y, X_test, C=C, class_weight=cw)
            oof_preds = oof_probs.argmax(axis=1)
            acc = accuracy_score(y, oof_preds)
            macro_f1 = f1_score(y, oof_preds, average="macro")
            print(f"{cw_name:10s} | {C:4.2f} | {acc:7.4f} | {macro_f1:12.4f}")
            cand = (macro_f1, acc, cw_name, C, oof_probs, test_probs)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand

    best_f1, best_acc, best_cw, best_c, best_oof, best_test = best
    print(f"\n=== Best LogisticRegression: {best_cw}, C={best_c} ===")
    print(f"OOF Accuracy: {best_acc:.4f} | OOF Macro-F1: {best_f1:.4f}")
    print(classification_report(y, best_oof.argmax(axis=1), target_names=le.classes_, digits=4))

    test_preds = le.inverse_transform(best_test.argmax(axis=1))
    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": test_preds})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0, "Missing predictions in submission!"
    sub.to_csv("submission_logreg_baseline.csv", index=False)
    print(f"Saved submission_logreg_baseline.csv ({len(sub)} rows).")


if __name__ == "__main__":
    main()
