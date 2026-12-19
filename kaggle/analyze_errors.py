"""Confusion matrix, top error pairs, and 3-way OOF blend analysis."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def main() -> None:
    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")
    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])
    classes = list(le.classes_)

    oof_rob = np.load("oof_distilroberta.npy")
    test_rob = np.load("test_distilroberta.npy")
    preds_rob = oof_rob.argmax(axis=1)

    print("=== distilroberta-base Confusion Matrix (rows=true, cols=pred) ===")
    cm = confusion_matrix(y, preds_rob)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    print(cm_df)

    print("\n=== Row-Normalized Recall / Error Rates (%) ===")
    cm_pct = (cm / cm.sum(axis=1, keepdims=True) * 100).round(1)
    print(pd.DataFrame(cm_pct, index=classes, columns=classes))

    # Top off-diagonal confusion pairs
    pairs = []
    for i, true_lbl in enumerate(classes):
        for j, pred_lbl in enumerate(classes):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], cm_pct[i, j], true_lbl, pred_lbl))
    pairs.sort(reverse=True)

    print("\n=== Top 10 Misclassification Pairs ===")
    for cnt, pct, t_lbl, p_lbl in pairs[:10]:
        print(f"  {t_lbl:8s} -> {p_lbl:8s}: {cnt:3d} posts ({pct:4.1f}% of {t_lbl})")

    # Sample high-confidence errors for top 3 pairs
    print("\n=== Sample High-Confidence Errors (Top 3 Pairs) ===")
    conf = oof_rob.max(axis=1)
    for _, _, t_lbl, p_lbl in pairs[:3]:
        t_idx = le.transform([t_lbl])[0]
        p_idx = le.transform([p_lbl])[0]
        mask = (y == t_idx) & (preds_rob == p_idx)
        sub_df = train_df[mask].copy()
        sub_df["pred_conf"] = conf[mask]
        sub_df = sub_df.sort_values("pred_conf", ascending=False).head(3)
        print(f"\n[{t_lbl} -> {p_lbl}]")
        for _, row in sub_df.iterrows():
            print(f"  (p={row['pred_conf']:.2f}) {row['text']}")

    # Quick 3-way OOF blend check using exact same 5 folds
    emb = np.load("embeddings_bge_small.npz")
    X_emb, X_emb_test = emb["X_train"], emb["X_test"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_classes = len(classes)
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

    best_3way = None
    for w_r in np.linspace(0.3, 0.8, 11):
        for w_e in np.linspace(0.1, 0.6, 11):
            w_t = 1.0 - w_r - w_e
            if w_t < -1e-9:
                continue
            w_t = max(0.0, w_t)
            oof_b = w_r * oof_rob + w_e * oof_emb + w_t * oof_tf
            p = oof_b.argmax(axis=1)
            f1 = f1_score(y, p, average="macro")
            acc = accuracy_score(y, p)
            if best_3way is None or (f1, acc) > (best_3way[0], best_3way[1]):
                best_3way = (f1, acc, w_r, w_e, w_t, oof_b)

    f1_3, acc_3, wr, we, wt, oof_3 = best_3way
    print(f"\n=== Best 3-Way Blend ({wr:.2f}*distilroberta + {we:.2f}*bge_emb + {wt:.2f}*tfidf) ===")
    print(f"OOF Accuracy: {acc_3:.4f} | OOF Macro-F1: {f1_3:.4f}")
    print(classification_report(y, oof_3.argmax(axis=1), target_names=classes, digits=4))

    test_3 = wr * test_rob + we * test_emb + wt * test_tf
    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": le.inverse_transform(test_3.argmax(axis=1))})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    sub.to_csv("submission_3way_blend.csv", index=False)
    print(f"Saved submission_3way_blend.csv ({len(sub)} rows).")


if __name__ == "__main__":
    main()
