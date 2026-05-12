# src/config.py
# Central configuration for paths, thresholds, and model settings.

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
TOXICITY_MODEL_PATH = MODELS_DIR / "toxicity_model.joblib"

# Model settings
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Emotion model
# Using a pre-trained HuggingFace model fine-tuned on GoEmotions.
# This avoids training from scratch and gives strong baseline performance.
EMOTION_MODEL_NAME = "SamLowe/roberta-base-go_emotions"

# Emotions classified as "negative" for impact scoring
NEGATIVE_EMOTIONS = {
    "anger",
    "annoyance",
    "disapproval",
    "disgust",
    "embarrassment",
    "fear",
    "grief",
    "nervousness",
    "remorse",
    "sadness",
    "confusion",
    "disappointment",
}
# Impact scoring
TOXICITY_WEIGHT = 0.6
EMOTION_WEIGHT = 0.4

# Thresholds for impact category
IMPACT_HIGH_THRESHOLD = 0.65
IMPACT_MEDIUM_THRESHOLD = 0.35

# LLM Reply Generator
# Uses HuggingFace Inference API (free tier). Set your token in .env
HF_API_URL = (
    "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
)
HF_TOKEN_ENV_KEY = "HF_API_TOKEN"

# Dataset URLs (for reference / download instructions)
JIGSAW_DATASET_INFO = (
    "https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data"
)
GOEMOTIONS_DATASET_INFO = (
    "https://huggingface.co/datasets/google-research-datasets/go_emotions"
)
