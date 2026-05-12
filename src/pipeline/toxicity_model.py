# src/pipeline/toxicity_model.py
# Trains a TF-IDF + Logistic Regression toxicity classifier.
# Design choice: LR is interpretable, fast to train, and competitive for
# binary text classification with TF-IDF features.

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline

from src.config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    RANDOM_STATE,
    TEST_SIZE,
    TFIDF_PATH,
    TOXICITY_MODEL_PATH,
    MODELS_DIR,
)


def build_pipeline() -> Pipeline:

    # Build a sklearn Pipeline: TF-IDF vectorizer + Logistic Regression.
    # Using a Pipeline ensures the vectorizer is fitted only on training data, preventing data leakage during evaluation.
    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,  # Apply log(1+tf) — helps with term frequency skew
        strip_accents="unicode",
        analyzer="word",
        min_df=2,  # Ignore extremely rare terms
    )
    lr = LogisticRegression(
        max_iter=1000,
        C=1.0,  # Inverse regularization strength
        solver="lbfgs",
        random_state=RANDOM_STATE,
        class_weight="balanced",  # Handles class imbalance in Jigsaw (~10% toxic)
    )
    return Pipeline([("tfidf", tfidf), ("classifier", lr)])


def train(
    df: pd.DataFrame, text_col: str = "clean_text", label_col: str = "label"
) -> dict:
    """
    Train the toxicity model and return evaluation metrics.

    Args:
        df: Preprocessed DataFrame.
        text_col: Column containing cleaned text.
        label_col: Column containing binary labels (0/1).

    Returns:
        dict with keys: pipeline, metrics, X_test, y_test
    """
    X = df[text_col].values
    y = df[label_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"Training on {len(X_train)} samples | Evaluating on {len(X_test)} samples")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["Clean", "Toxic"], zero_division=0
        )
    )

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
    }


def save_model(pipeline: Pipeline) -> None:  # Persist the trained pipeline to disk.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, TOXICITY_MODEL_PATH)
    print(f"Model saved to {TOXICITY_MODEL_PATH}")


def load_model() -> Pipeline:  # Load the trained pipeline from disk.
    if not TOXICITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {TOXICITY_MODEL_PATH}. "
            "Run train_pipeline.py first."
        )
    return joblib.load(TOXICITY_MODEL_PATH)


def predict_toxicity(text: str, pipeline: Pipeline = None) -> float:
    """
    Return toxicity probability for a single input string.

    Args:
        text: Cleaned input text.
        pipeline: Optional pre-loaded pipeline. Loaded from disk if None.

    Returns:
        Float in [0, 1] — probability of being toxic.
    """
    if pipeline is None:
        pipeline = load_model()
    prob = pipeline.predict_proba([text])[0][1]
    return round(float(prob), 4)
