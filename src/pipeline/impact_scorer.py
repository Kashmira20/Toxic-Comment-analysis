# src/pipeline/impact_scorer.py
# Combines toxicity and emotion scores into a single impact score,
# classifies severity, and returns actionable suggestions.

from dataclasses import dataclass
from src.config import (
    TOXICITY_WEIGHT,
    EMOTION_WEIGHT,
    IMPACT_HIGH_THRESHOLD,
    IMPACT_MEDIUM_THRESHOLD,
)


@dataclass
class ImpactResult:
    """
    Structured output from the impact scoring pipeline.
    Attributes:
        toxicity_score: Float [0, 1] — probability from LR model.
        negative_emotion_score: Float [0, 1] — aggregated negative emotions.
        impact_score: Float [0, 1] — weighted combination.
        category: 'Low', 'Medium', or 'High'
        suggestion: Plain-text recommended action.
        top_emotion: Top detected emotion label.
        all_emotions: Full emotion score dict.
    """

    toxicity_score: float
    negative_emotion_score: float
    impact_score: float
    category: str
    suggestion: str
    top_emotion: str
    all_emotions: dict


def calculate_impact_score(
    toxicity_score: float, negative_emotion_score: float
) -> float:
    """
    Weighted combination formula:
      Impact = 0.6 * toxicity + 0.4 * negative_emotion

    Weights reflect that explicit toxicity is a stronger signal than
    inferred emotional impact, which can be ambiguous.

    Args:
        toxicity_score: Output from toxicity model (0-1).
        negative_emotion_score: Aggregated negative emotion score (0-1).

    Returns:
        Impact score in [0, 1], rounded to 4 decimal places.
    """
    score = (TOXICITY_WEIGHT * toxicity_score) + (
        EMOTION_WEIGHT * negative_emotion_score
    )
    return round(min(score, 1.0), 4)


def classify_impact(impact_score: float) -> str:
    """
    Map a numeric impact score to a category string.

    Thresholds:
      - >= 0.65  -> High   (Harmful)
      - >= 0.35  -> Medium (Concerning)
      - < 0.35   -> Low    (Safe)
    """
    if impact_score >= IMPACT_HIGH_THRESHOLD:
        return "High"
    elif impact_score >= IMPACT_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def get_suggestion(category: str) -> str:
    """
    Return an actionable recommendation based on impact category.

    Args:
        category: One of 'Low', 'Medium', 'High'.

    Returns:
        Human-readable suggestion string.
    """
    suggestions = {
        "High": (
            "This comment is harmful. Do not engage with this user. "
            "Consider blocking or reporting them to protect your mental health."
        ),
        "Medium": (
            "This comment is concerning. You may choose to ignore it or "
            "respond cautiously. Avoid escalating the conversation."
        ),
        "Low": (
            "This comment appears safe. No action needed. "
            "Feel free to engage normally."
        ),
    }
    return suggestions.get(category, "Unable to determine suggestion.")


def score_comment(
    toxicity_score: float,
    negative_emotion_score: float,
    top_emotion: str,
    all_emotions: dict,
) -> ImpactResult:
    """
    Full scoring pipeline — computes impact, category, and suggestion.

    Args:
        toxicity_score: From toxicity_model.predict_toxicity().
        negative_emotion_score: From emotion_model.get_negative_emotion_score().
        top_emotion: Top detected emotion label.
        all_emotions: Full dict of emotion scores.

    Returns:
        ImpactResult dataclass with all outputs.
    """
    impact_score = calculate_impact_score(toxicity_score, negative_emotion_score)
    category = classify_impact(impact_score)
    suggestion = get_suggestion(category)

    return ImpactResult(
        toxicity_score=toxicity_score,
        negative_emotion_score=negative_emotion_score,
        impact_score=impact_score,
        category=category,
        suggestion=suggestion,
        top_emotion=top_emotion,
        all_emotions=all_emotions,
    )
