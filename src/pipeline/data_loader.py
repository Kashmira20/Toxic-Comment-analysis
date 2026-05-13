# src/pipeline/data_loader.py
# Loads and prepares datasets for training.

import pandas as pd
from pathlib import Path

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils.preprocessor import batch_clean

try:
    from datasets import load_dataset as _hf_load_dataset

    _HF_DATASETS_AVAILABLE = True
except ImportError:
    _HF_DATASETS_AVAILABLE = False


def load_jigsaw_data(csv_path=None, sample_size=None):
    """Load Jigsaw toxic comment dataset from a local CSV file."""
    if csv_path is None:
        csv_path = RAW_DATA_DIR / "jigsaw_train.csv"

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["comment_text"])

    toxic_columns = [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]
    existing_cols = [c for c in toxic_columns if c in df.columns]
    df["label"] = (df[existing_cols].sum(axis=1) > 0).astype(int)
    df = df[["comment_text", "label"]].rename(columns={"comment_text": "text"})

    if sample_size:
        df = (
            df.groupby("label", group_keys=False)
            .apply(lambda x: x.sample(min(len(x), sample_size // 2), random_state=42))
            .reset_index(drop=True)
        )

    print(
        f"Jigsaw loaded: {len(df)} rows | "
        f"Toxic: {df['label'].sum()} | Clean: {(df['label'] == 0).sum()}"
    )
    return df


def load_goemotions_data(split="train", sample_size=None):
    """Load GoEmotions dataset from HuggingFace. Requires: pip install datasets"""
    if not _HF_DATASETS_AVAILABLE:
        raise ImportError(
            "The 'datasets' package is required. Install with: pip install datasets"
        )
    dataset = _hf_load_dataset("go_emotions", "simplified", split=split)
    df = pd.DataFrame({"text": dataset["text"], "labels": dataset["labels"]})
    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(
            drop=True
        )
    print(f"GoEmotions loaded: {len(df)} rows")
    return df


def preprocess_and_save(df, filename):
    """Run text cleaning and persist to processed/."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Cleaning text...")
    df = df.copy()
    df["clean_text"] = batch_clean(df["text"].tolist())
    df = df[df["clean_text"].str.strip().str.len() > 0].reset_index(drop=True)
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    return df


def generate_synthetic_data(n_samples=500):
    """Generate synthetic data for testing when Jigsaw CSV is unavailable."""
    toxic_templates = [
        "you are completely worthless and stupid",
        "i hate you so much just go away",
        "nobody likes you you total failure",
        "shut up you idiot i dont care",
        "you should just disappear forever",
        "get lost nobody wants you here",
        "you are absolutely pathetic and useless",
        "i despise everything about you",
        "you make everyone sick with your presence",
        "you are the worst person i have ever met",
    ]
    clean_templates = [
        "that is a really interesting point you made",
        "i disagree but i respect your perspective",
        "thanks for sharing your thoughts on this",
        "could you please explain that further",
        "i appreciate your feedback here",
        "great work on this project today",
        "there is room for improvement but good effort",
        "happy to discuss this topic further",
        "this is a thoughtful and well considered comment",
        "i agree with what you have said here",
    ]

    reps = max(1, (n_samples // 2) // len(toxic_templates) + 1)
    toxic_samples = (toxic_templates * reps)[: n_samples // 2]
    clean_samples = (clean_templates * reps)[: n_samples // 2]

    texts = toxic_samples + clean_samples
    labels = [1] * len(toxic_samples) + [0] * len(clean_samples)

    df = pd.DataFrame({"text": texts, "label": labels})
    df["clean_text"] = batch_clean(df["text"].tolist())
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(
        f"Synthetic dataset: {len(df)} rows | "
        f"Toxic: {df['label'].sum()} | Clean: {(df['label'] == 0).sum()}"
    )
    return df
