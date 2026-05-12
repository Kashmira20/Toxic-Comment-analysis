# src/pipeline/data_loader.py
# Loads and prepares datasets for training.
# Supports: Jigsaw toxic comment CSV, GoEmotions (via HuggingFace datasets).

import pandas as pd
import numpy as np
from pathlib import Path
from datasets import load_dataset
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils.preprocessor import batch_clean


def load_jigsaw_data(csv_path: str = None, sample_size: int = None) -> pd.DataFrame:
    """
    Load Jigsaw toxic comment dataset from a local CSV file.

    The Jigsaw dataset has columns: id, comment_text, toxic, severe_toxic,
    obscene, threat, insult, identity_hate.

    We collapse all sub-labels into a single binary 'label':
      - 1 if any toxicity flag is set
      - 0 otherwise

    Args:
        csv_path: Path to train.csv. Defaults to data/raw/jigsaw_train.csv.
        sample_size: Optional row limit for fast experimentation.

    Returns:
        DataFrame with columns: ['text', 'label']
    """
    if csv_path is None:
        csv_path = RAW_DATA_DIR / "jigsaw_train.csv"

    df = pd.read_csv(csv_path)

    # Drop rows with missing comment text
    df = df.dropna(subset=["comment_text"])

    # Create binary label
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
        # Stratified sample to preserve class ratio
        df = (
            df.groupby("label", group_keys=False)
            .apply(lambda x: x.sample(min(len(x), sample_size // 2), random_state=42))
            .reset_index(drop=True)
        )

    print(
        f"Jigsaw dataset loaded: {len(df)} rows | Toxic: {df['label'].sum()} | Clean: {(df['label'] == 0).sum()}"
    )
    return df


def load_goemotions_data(split: str = "train", sample_size: int = None) -> pd.DataFrame:
    """
    Load GoEmotions dataset from HuggingFace.

    GoEmotions has 28 emotion labels. We keep text and the full label list.
    This is used for emotion model reference, not for training the toxicity model.

    Args:
        split: 'train', 'validation', or 'test'
        sample_size: Optional row limit.

    Returns:
        DataFrame with columns: ['text', 'labels']
    """
    dataset = load_dataset("go_emotions", "simplified", split=split)
    df = pd.DataFrame({"text": dataset["text"], "labels": dataset["labels"]})

    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=42).reset_index(
            drop=True
        )

    print(f"GoEmotions dataset loaded: {len(df)} rows")
    return df


def preprocess_and_save(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    Run text cleaning on a dataset and persist to processed/.

    Args:
        df: DataFrame with a 'text' column.
        filename: Output CSV filename (e.g., 'jigsaw_clean.csv').

    Returns:
        DataFrame with a new 'clean_text' column added.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Cleaning text...")
    df["clean_text"] = batch_clean(df["text"].tolist())

    # Drop rows that became empty after cleaning
    df = df[df["clean_text"].str.strip().str.len() > 0].reset_index(drop=True)

    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    return df


def generate_synthetic_data(n_samples: int = 500) -> pd.DataFrame:
    """
    Generate a small synthetic dataset for testing when Jigsaw CSV is unavailable.

    This is NOT for production training — only for unit tests and CI runs.

    Returns:
        DataFrame with columns: ['text', 'label', 'clean_text']
    """
    toxic_samples = [
        "you are completely worthless and stupid",
        "i hate you so much go away",
        "nobody likes you, you failure",
        "shut up you idiot i dont care",
        "you should just disappear forever",
    ] * (n_samples // 10)

    clean_samples = [
        "that is a really interesting point",
        "i disagree but i respect your view",
        "thanks for sharing your perspective",
        "could you explain that further please",
        "i appreciate your feedback on this",
    ] * (n_samples // 10)

    texts = toxic_samples[: n_samples // 2] + clean_samples[: n_samples // 2]
    labels = [1] * (n_samples // 2) + [0] * (n_samples // 2)

    df = pd.DataFrame({"text": texts, "label": labels})
    df["clean_text"] = batch_clean(df["text"].tolist())

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Synthetic dataset generated: {len(df)} rows")
    return df
