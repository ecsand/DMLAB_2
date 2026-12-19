"""5-fold StratifiedKFold fine-tuning of distilroberta-base (dynamic padding + FP16)."""

import random
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "distilroberta-base"
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 3
LR = 3e-5
WEIGHT_DECAY = 0.01
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, encodings: dict, labels: np.ndarray | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(**inputs).logits
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.vstack(probs)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device: {device} (amp={use_amp})", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train_df = pd.read_csv("cleaned_train.csv")
    test_df = pd.read_csv("cleaned_test.csv")

    le = LabelEncoder()
    y = le.fit_transform(train_df["label"])
    n_classes = len(le.classes_)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_enc = tokenizer(
        train_df["text"].astype(str).tolist(),
        truncation=True,
        max_length=MAX_LEN,
    )
    test_enc = tokenizer(
        test_df["text"].astype(str).tolist(),
        truncation=True,
        max_length=MAX_LEN,
    )

    test_loader = DataLoader(TextDataset(test_enc), batch_size=64, shuffle=False, collate_fn=collator)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(test_df), n_classes), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df, y), start=1):
        print(f"\n--- Fold {fold}/5 ---", flush=True)
        set_seed(SEED + fold)

        tr_enc = {k: [v[i] for i in tr_idx] for k, v in train_enc.items()}
        va_enc = {k: [v[i] for i in va_idx] for k, v in train_enc.items()}
        tr_loader = DataLoader(TextDataset(tr_enc, y[tr_idx]), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)
        va_loader = DataLoader(TextDataset(va_enc, y[va_idx]), batch_size=64, shuffle=False, collate_fn=collator)

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=n_classes, use_kernels=False, dtype=torch.float32
        )
        model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        total_steps = len(tr_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        best_f1 = -1.0
        best_va_probs = None
        best_state = None

        for epoch in range(1, EPOCHS + 1):
            model.train()
            tr_loss = 0.0
            for batch in tr_loader:
                optimizer.zero_grad()
                inputs = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(**inputs).loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                tr_loss += loss.item()

            va_probs = predict(model, va_loader, device, use_amp)
            va_preds = va_probs.argmax(axis=1)
            va_acc = accuracy_score(y[va_idx], va_preds)
            va_f1 = f1_score(y[va_idx], va_preds, average="macro")
            print(
                f"Epoch {epoch}/{EPOCHS} | loss={tr_loss/len(tr_loader):.4f} | val_acc={va_acc:.4f} | val_macro_f1={va_f1:.4f}",
                flush=True,
            )

            if va_f1 > best_f1:
                best_f1 = va_f1
                best_va_probs = va_probs
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        oof_probs[va_idx] = best_va_probs
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_probs += predict(model, test_loader, device, use_amp) / 5.0

        del model, optimizer, scheduler, scaler, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_preds = oof_probs.argmax(axis=1)
    oof_acc = accuracy_score(y, oof_preds)
    oof_f1 = f1_score(y, oof_preds, average="macro")
    print("\n=== 5-Fold distilroberta-base OOF Results ===", flush=True)
    print(f"OOF Accuracy: {oof_acc:.4f} | OOF Macro-F1: {oof_f1:.4f}", flush=True)
    print(classification_report(y, oof_preds, target_names=le.classes_, digits=4), flush=True)

    np.save("oof_distilroberta.npy", oof_probs)
    np.save("test_distilroberta.npy", test_probs)

    test_preds = le.inverse_transform(test_probs.argmax(axis=1))
    sub = pd.DataFrame({"post_id": test_df["post_id"], "label": test_preds})
    sample_sub = pd.read_csv("sampleSubmission.csv")[["post_id"]]
    sub = sample_sub.merge(sub, on="post_id", how="left")
    assert sub["label"].isna().sum() == 0, "Missing predictions in submission!"
    sub.to_csv("submission_distilroberta.csv", index=False)
    print(f"Saved submission_distilroberta.csv ({len(sub)} rows).", flush=True)


if __name__ == "__main__":
    main()
