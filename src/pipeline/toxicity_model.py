# src/pipeline/toxicity_model.py
# Trains a TF-IDF + Logistic Regression toxicity classifier.

import joblib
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
    TOXICITY_MODEL_PATH,
    MODELS_DIR,
)


def build_pipeline():
    """Build sklearn Pipeline: TF-IDF vectorizer + Logistic Regression."""
    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        min_df=2,
    )
    lr = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    return Pipeline([("tfidf", tfidf), ("classifier", lr)])


def train(df, text_col="clean_text", label_col="label"):
    """Train the toxicity model and return evaluation metrics."""
    X = df[text_col].values
    y = df[label_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"Training on {len(X_train)} samples | Evaluating on {len(X_test)} samples")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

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


def save_model(pipeline):
    """Persist the trained pipeline to disk."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, TOXICITY_MODEL_PATH)
    print(f"Model saved to {TOXICITY_MODEL_PATH}")


def load_model():
    """Load the trained pipeline from disk."""
    if not TOXICITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {TOXICITY_MODEL_PATH}. "
            "Run train_pipeline.py first."
        )
    return joblib.load(TOXICITY_MODEL_PATH)


def predict_toxicity(text, pipeline=None):
    """Return toxicity probability (0-1) for a single input string."""
    if pipeline is None:
        pipeline = load_model()
    prob = pipeline.predict_proba([text])[0][1]
    return round(float(prob), 4)
