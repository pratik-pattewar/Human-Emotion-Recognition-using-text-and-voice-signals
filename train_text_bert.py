import argparse
import csv
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_text_dataset_from_dirs(base_dir: str):
    texts = []
    labels = []
    root = Path(base_dir)
    if not root.exists():
        return texts, labels

    for label_folder in sorted(root.iterdir()):
        if not label_folder.is_dir():
            continue
        for file_path in sorted(label_folder.glob("*.txt")):
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
                text = text.replace("\r", " ").replace("\n", " ").strip()
                if text:
                    texts.append(text)
                    labels.append(label_folder.name)
            except Exception:
                continue

    return texts, labels


def load_text_dataset_from_csv(csv_path: str):
    texts = []
    labels = []
    if not os.path.exists(csv_path):
        return texts, labels

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("Utterance") or row.get("text") or ""
            label = row.get("Emotion") or row.get("label") or ""
            if not text or not label:
                continue
            text = text.replace("\r", " ").replace("\n", " ").strip()
            if not text:
                continue
            texts.append(text)
            labels.append(label.strip().lower())

    return texts, labels


def write_text_csv(texts, labels, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame({"text": texts, "label": labels})
    df.to_csv(output_path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)
    print(f"✓ Text CSV written to {output_path} ({len(df)} rows)")


def ensure_text_csvs(train_dir, test_dir, csv_dir):
    os.makedirs(csv_dir, exist_ok=True)

    train_texts, train_labels = load_text_dataset_from_dirs(train_dir)
    test_texts, test_labels = load_text_dataset_from_dirs(test_dir)

    if not train_texts and not test_texts:
        print(f"❌ No text dataset files found in '{train_dir}' or '{test_dir}'.")
        print("Add .txt files organized by label folders and rerun this script.")
        return None, None, None, None

    if train_texts:
        train_csv = os.path.join(csv_dir, "text_train.csv")
        write_text_csv(train_texts, train_labels, train_csv)
    else:
        train_csv = None

    if test_texts:
        test_csv = os.path.join(csv_dir, "text_test.csv")
        write_text_csv(test_texts, test_labels, test_csv)
    else:
        test_csv = None

    return train_texts, train_labels, test_texts, test_labels


def create_data_loader(texts, labels, tokenizer, max_length, batch_size, shuffle=False, sampler=None):
    dataset = TextDataset(texts, labels, tokenizer, max_length)
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")
    if sampler is not None:
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_fn)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


def compute_class_weights(labels):
    counts = np.bincount(labels)
    weights = 1.0 / (counts + 1e-6)
    normalized = weights * (len(labels) / weights.sum())
    sample_weights = normalized[labels]
    return torch.tensor(normalized, dtype=torch.float), sample_weights


def train_epoch(model, data_loader, optimizer, device, loss_fn, scheduler=None):
    model.train()
    total_loss = 0
    correct_predictions = 0
    data_count = 0

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * input_ids.size(0)
        predictions = torch.argmax(logits, dim=1)
        correct_predictions += (predictions == labels).sum().item()
        data_count += input_ids.size(0)

    return total_loss / max(data_count, 1), correct_predictions / max(data_count, 1)


def eval_model(model, data_loader, device):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    data_count = 0

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item() * input_ids.size(0)
            predictions = torch.argmax(logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            data_count += input_ids.size(0)

    return total_loss / max(data_count, 1), correct_predictions / max(data_count, 1)


def train_bert_text_model(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    model_name,
    max_length,
    batch_size,
    epochs,
    output_dir,
    learning_rate,
    patience=2,
):
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    y_val = label_encoder.transform(val_labels)
    num_labels = len(label_encoder.classes_)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="single_label_classification",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class_weights, sample_weights = compute_class_weights(np.array(y_train))
    train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_data_loader = create_data_loader(
        train_texts,
        y_train,
        tokenizer,
        max_length,
        batch_size,
        sampler=train_sampler,
    )
    val_data_loader = create_data_loader(val_texts, y_val, tokenizer, max_length, batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_data_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    loss_fn = CrossEntropyLoss(weight=class_weights.to(device))

    best_val_acc = 0.0
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_data_loader, optimizer, device, loss_fn, scheduler)
        val_loss, val_acc = eval_model(model, val_data_loader, device)
        print(
            f"Epoch {epoch}/{epochs} — train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} after {patience} epochs without improvement.")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer.save_pretrained(output_dir)

    label_encoder_path = os.path.join(output_dir, "label_encoder.pkl")
    with open(label_encoder_path, "wb") as f:
        pickle.dump(label_encoder, f)

    print(f"✓ BERT model saved to {output_dir}")
    print(f"✓ Label encoder saved to {label_encoder_path}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Train a BERT text emotion model from folder-based text data and save CSV files."
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default="train_for_text",
        help="Directory with labeled training text folders.",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default="test_for_text",
        help="Directory with labeled test text folders.",
    )
    parser.add_argument(
        "--csv-dir",
        type=str,
        default="data/text",
        help="Directory where generated CSV files will be saved.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/text_emotion_bert",
        help="Output directory for saved BERT model and tokenizer.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="distilbert-base-uncased",
        help="Hugging Face model name for text classification.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum token length for BERT input.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate for BERT optimizer.",
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        default="dev_sent_emo.csv",
        help="Optional CSV file with additional training examples.",
    )
    parser.add_argument(
        "--val-csv",
        type=str,
        default="",
        help="Optional CSV file with additional validation examples.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early stopping patience for validation improvement.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split fraction when no test directory data is available.",
    )
    args = parser.parse_args()

    train_texts, train_labels, test_texts, test_labels = ensure_text_csvs(
        args.train_dir, args.test_dir, args.csv_dir
    )

    if train_texts is None:
        return

    if args.train_csv and os.path.exists(args.train_csv):
        csv_texts, csv_labels = load_text_dataset_from_csv(args.train_csv)
        if csv_texts:
            print(f"Loaded {len(csv_texts)} texts from {args.train_csv} into training data.")
            train_texts.extend(csv_texts)
            train_labels.extend(csv_labels)

    if args.val_csv and os.path.exists(args.val_csv):
        val_csv_texts, val_csv_labels = load_text_dataset_from_csv(args.val_csv)
        if val_csv_texts:
            print(f"Loaded {len(val_csv_texts)} texts from {args.val_csv} into validation data.")
            test_texts.extend(val_csv_texts)
            test_labels.extend(val_csv_labels)

    if not test_texts and train_texts:
        print("⚠️ No separate test folder data found. Splitting training data into train/validation.")
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_texts,
            train_labels,
            test_size=args.test_size,
            random_state=42,
            stratify=train_labels,
        )
    else:
        val_texts, val_labels = test_texts, test_labels

    print("Training distribution:", dict(Counter(train_labels)))
    print("Validation distribution:", dict(Counter(val_labels)))

    if len(train_texts) < 2 or len(val_texts) < 1:
        print("❌ Not enough text samples to train or validate. Add more labeled text files.")
        return

    train_bert_text_model(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
