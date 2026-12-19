"""TF-IDF (word + char_wb) LogisticRegression and OOF probability blend with frozen bge-small embeddings."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def run_tfidf_cv(
    train_texts: pd.Series,
    test_texts: pd.Series,
    y: np.ndarray,
    C: float,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(test_texts), n_classes), dtype=np.float64)

    for tr_idx, va_idx in skf.split(train_texts, y):
        vec_word = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=30000,
        )
        vec_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3,
            max_features=50000,
        )

        X_tr = hstack([
            vec_word.fit_transform(train_texts.iloc[tr_idx]),
            vec_char.fit_transform(train_texts.iloc[tr_idx]),
        ])
        X_va = hstack([
            vec_word.transform(train_texts.iloc[va_idx]),
            vec_char.transform(train_texts.iloc[va_idx]),
        ])
        X_te = hstack([
            vec_word.transform(test_texts),
            vec_char.transform(test_texts),
        ])

        clf = LogisticRegression(C=C, max_iter=2000, random_state=42)
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)
        test_probs += clf.predict_proba(X_te) / n_splits

    return oof_probs, test_probs


def run_emb_cv(
    X: np.ndarray,
    y: np.ndarray,
    X_test: np.ndarray,
    C: float = 1.0,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_classes = len(np.unique(y))
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_test), n_classes), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X, y):
        clf = LogisticRegression(C=C, max_iter=2000, random_state=42)
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])
        test_probs += clf.predict_proba(X_test) / n_splits

    return oof_probs, test_probs


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")
    emb = np.load("embeddings_bge_small.npz")
    X_emb, X_emb_test = emb["X_train"], emb["X_test"]

    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])

    oof_emb, test_emb = run_emb_cv(X_emb, y, X_emb_test, C=1.0)
    print(
        f"bge-small LogReg (C=1.0): "
        f"Acc={accuracy_score(y, oof_emb.argmax(1)):.4f} | "
        f"Macro-F1={f1_score(y, oof_emb.argmax(1), average='macro'):.4f}\n"
    )

    best_tfidf = None
    print("TF-IDF C | OOF Acc | OOF Macro-F1")
    print("-" * 34)
    for C in [0.5, 1.0, 2.0, 4.0]:
        oof_tf, test_tf = run_tfidf_cv(
            train_df["text"].astype(str),
            test_df["text"].astype(str),
            y,
            C=C,
        )
        acc = accuracy_score(y, oof_tf.argmax(1))
        f1 = f1_score(y, oof_tf.argmax(1), average="macro")
        print(f"{C:8.2f} | {acc:7.4f} | {f1:12.4f}")
        if best_tfidf is None or (f1, acc) > (best_tfidf[0], best_tfidf[1]):
            best_tfidf = (f1, acc, C, oof_tf, test_tf)

    _, _, best_c, oof_tf, test_tf = best_tfidf
    print(f"\nBest TF-IDF LogReg: C={best_c}")

    print("\nBlend weight w (w * bge_emb + (1 - w) * tfidf):")
    print("w    | OOF Acc | OOF Macro-F1")
    print("-" * 30)
    best_blend = None
    for w in np.linspace(0.0, 1.0, 11):
        oof_b = w * oof_emb + (1.0 - w) * oof_tf
        acc = accuracy_score(y, oof_b.argmax(1))
        f1 = f1_score(y, oof_b.argmax(1), average="macro")
        print(f"{w:4.1f} | {acc:7.4f} | {f1:12.4f}")
        if best_blend is None or (f1, acc) > (best_blend[0], best_blend[1]):
            best_blend = (f1, acc, w, oof_b)

    best_f1, best_acc, best_w, best_oof = best_blend
    print(f"\n=== Best Blend (w={best_w:.1f}) ===")
    print(f"OOF Accuracy: {best_acc:.4f} | OOF Macro-F1: {best_f1:.4f}")
    print(classification_report(y, best_oof.argmax(1), target_names=le.classes_, digits=4))

    test_blend = best_w * test_emb + (1.0 - best_w) * test_tf
    test_preds = le.inverse_transform(test_blend.argmax(axis=1))
    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": test_preds})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0, "Missing predictions in submission!"
    sub.to_csv("submission_emb_tfidf_blend.csv", index=False)
    print(f"Saved submission_emb_tfidf_blend.csv ({len(sub)} rows).")


if __name__ == "__main__":
    main()
