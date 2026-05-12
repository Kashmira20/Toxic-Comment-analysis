# src/pipeline/emotion_model.py
# Wraps a pre-trained HuggingFace model for emotion detection.
# Design choice: Use SamLowe/roberta-base-go_emotions (fine-tuned on GoEmotions)

'''
 rather than training from scratch. Reasons:
   - GoEmotions has 58k samples with 28 labels — complex multi-label task
   - RoBERTa + fine-tuning gives ~0.46 macro-F1 (SOTA for this dataset)
   - Training from scratch is expensive and slow without a GPU
   - Pre-trained model gives production-ready accuracy in seconds
'''

from transformers import pipeline as hf_pipeline
from functools import lru_cache
from src.config import EMOTION_MODEL_NAME, NEGATIVE_EMOTIONS

@lru_cache(maxsize=1)
def _load_emotion_pipeline():
    """
    Load and cache the emotion classification pipeline.
    lru_cache ensures the model is loaded only once per session,
    avoiding repeated disk reads and initialization overhead.
    """
    print(f"Loading emotion model: {EMOTION_MODEL_NAME}")
    return hf_pipeline(
        task="text-classification",
        model=EMOTION_MODEL_NAME,
        top_k=None,       # Return scores for ALL emotion labels
        truncation=True,
        max_length=512
    )

def get_emotion_scores(text: str) -> dict:
    """
    Return a dictionary of {emotion: score} for the input text.

    Args:
        text: Raw or cleaned input string.

    Returns:
        dict mapping emotion label (str) to confidence score (float).
        Example: {"joy": 0.82, "anger": 0.05, ...}
    """
    emotion_pipe = _load_emotion_pipeline()
    results = emotion_pipe(text[:512])  # Truncate to model max length

    # results is a list of lists: [[{"label": "joy", "score": 0.82}, ...]]
    scores = {item["label"]: round(item["score"], 4) for item in results[0]}
    return scores

def get_negative_emotion_score(text: str) -> tuple:
    """
    Compute an aggregated negative emotion score from all emotion outputs.

    Method:
      - Sum scores for all emotions classified as negative
      - Clip to [0, 1]
      - Also return the top detected emotion for display

    Args:
        text: Input comment string.

    Returns:
        Tuple of (negative_score: float, top_emotion: str, all_scores: dict)
    """
    all_scores = get_emotion_scores(text)

    # Sum probabilities of negative emotions
    negative_score = sum(
        score for label, score in all_scores.items()
        if label in NEGATIVE_EMOTIONS
    )
    negative_score = round(min(negative_score, 1.0), 4)

    # Top emotion (highest scoring regardless of polarity)
    top_emotion = max(all_scores, key=all_scores.get)

    return negative_score, top_emotion, all_scores
