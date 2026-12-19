"""Data cleaning, deduplication, and negation-safe stopword removal."""

import re
import pandas as pd

# Standard English stopwords (NLTK/sklearn-style) excluding negations, contrastives, and intensifiers.
BASE_STOPWORDS = {
    "a", "about", "above", "after", "again", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "by",
    "can", "could",
    "did", "do", "does", "doing", "down", "during",
    "each",
    "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself",
    "me", "my", "myself",
    "of", "off", "on", "once", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to",
    "under", "until", "up",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
}

NEGATION_SAFE_KEEP = {
    "not", "no", "nor", "never", "neither", "none", "nothing", "nowhere", "nobody",
    "but", "however", "yet", "although", "though",
    "very", "too", "more", "most", "less", "least", "only", "just", "even", "still", "always",
    "against", "without",
}

STOPWORDS = BASE_STOPWORDS - NEGATION_SAFE_KEEP
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def remove_negation_safe_stopwords(text: str) -> str:
    """Remove filler stopwords while keeping negations, contractions, punctuation, and emojis."""
    tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]+", str(text))
    kept = []
    for tok in tokens:
        if WORD_RE.fullmatch(tok) and tok.lower() in STOPWORDS:
            continue
        kept.append(tok)
    cleaned = " ".join(kept)
    # Re-attach common punctuation cleanly
    cleaned = re.sub(r"\s+([.,!?;:)\]}'\"])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    cleaned = cleaned.strip()
    return cleaned if cleaned else str(text).strip()


def clean_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    data_id = pd.read_csv("data_identification.csv")
    emotion = pd.read_csv("emotion.csv")
    posts = pd.read_json("final_posts.json")

    # Sanity checks
    assert data_id.isna().sum().sum() == 0, "Missing values in data_identification.csv"
    assert emotion.isna().sum().sum() == 0, "Missing values in emotion.csv"
    assert posts.isna().sum().sum() == 0, "Missing values in final_posts.json"

    posts = posts.drop_duplicates(subset=["post_id"]).copy()
    df = posts.merge(data_id, on="post_id", how="inner")

    train_df = df[df["set"] == "train"].merge(emotion, on="post_id", how="inner").copy()
    test_df = df[df["set"] == "test"].copy()

    n_train_raw = len(train_df)

    # 1. Drop all rows whose text has conflicting labels in train
    label_counts = train_df.groupby("text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    n_conflicting_rows = int(train_df["text"].isin(conflicting_texts).sum())
    train_df = train_df[~train_df["text"].isin(conflicting_texts)].copy()

    # 2. Deduplicate remaining exact-text duplicates in train
    n_before_dedup = len(train_df)
    train_df = train_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    n_exact_dups_dropped = n_before_dedup - len(train_df)

    # 3. Remove negation-safe stopwords
    train_df["text_clean"] = train_df["text"].map(remove_negation_safe_stopwords)
    test_df["text_clean"] = test_df["text"].map(remove_negation_safe_stopwords)

    print(f"Train raw: {n_train_raw}")
    print(f"Dropped conflicting-label rows ({len(conflicting_texts)} unique texts): {n_conflicting_rows}")
    print(f"Dropped remaining exact-text duplicates: {n_exact_dups_dropped}")
    print(f"Train clean: {len(train_df)}")
    print(f"Test (all preserved): {len(test_df)}")
    print("\nTrain class distribution after cleaning:")
    print(train_df["label"].value_counts())

    train_df[["post_id", "text", "text_clean", "label"]].to_csv("cleaned_train.csv", index=False)
    test_df[["post_id", "text", "text_clean"]].to_csv("cleaned_test.csv", index=False)
    return train_df, test_df


if __name__ == "__main__":
    clean_datasets()
