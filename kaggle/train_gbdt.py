"""Frozen sentence embeddings + LightGBM GBDT baseline with 5-fold StratifiedKFold CV."""

import os
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMB_CACHE = "embeddings_bge_small.npz"


def get_embeddings(train_texts: list[str], test_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if os.path.exists(EMB_CACHE):
        data = np.load(EMB_CACHE)
        if len(data["X_train"]) == len(train_texts) and len(data["X_test"]) == len(test_texts):
            print(f"Loaded cached embeddings from {EMB_CACHE}")
            return data["X_train"], data["X_test"]

    print(f"Encoding {len(train_texts)} train + {len(test_texts)} test posts with {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    X_train = model.encode(train_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    X_test = model.encode(test_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    np.savez_compressed(EMB_CACHE, X_train=X_train, X_test=X_test)
    return X_train, X_test


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    class_weight: str | None,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test), n_classes), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        clf = LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.5,
            reg_lambda=1.0,
            class_weight=class_weight,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X[tr_idx],
            y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])
        test_probs += clf.predict_proba(X_test) / n_splits

    return oof_probs, test_probs


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")

    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])

    X_train, X_test = get_embeddings(
        train_df["text_clean"].astype(str).tolist(),
        test_df["text_clean"].astype(str).tolist(),
    )
    print(f"Embedding shape: train={X_train.shape}, test={X_test.shape}\n")

    results = {}
    for name, cw in [("unweighted", None), ("balanced", "balanced")]:
        oof_probs, test_probs = run_cv(X_train, y, X_test, class_weight=cw)
        oof_preds = oof_probs.argmax(axis=1)
        acc = accuracy_score(y, oof_preds)
        macro_f1 = f1_score(y, oof_preds, average="macro")
        print(f"=== LightGBM ({name}) ===")
        print(f"OOF Accuracy: {acc:.4f} | OOF Macro-F1: {macro_f1:.4f}")
        print(classification_report(y, oof_preds, target_names=le.classes_, digits=4))
        results[name] = (acc, macro_f1, oof_probs, test_probs)

    # Save submission from the higher Macro-F1 model (tie-break: accuracy)
    best_name = max(results, key=lambda k: (results[k][1], results[k][0]))
    best_test_probs = results[best_name][3]
    test_preds = le.inverse_transform(best_test_probs.argmax(axis=1))

    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": test_preds})
    # Match exact sampleSubmission.csv row order
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0, "Missing predictions in submission!"
    sub.to_csv("submission_gbdt_baseline.csv", index=False)
    print(f"Saved submission_gbdt_baseline.csv using '{best_name}' model ({len(sub)} rows).")
    print("Predicted test label distribution:")
    print(sub["label"].value_counts())


if __name__ == "__main__":
    main()
