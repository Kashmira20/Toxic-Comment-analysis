# src/analyzer.py
# Orchestrates the full analysis pipeline for a single comment.
# This is the main entry point used by both the API and the Streamlit UI.

from dataclasses import dataclass, asdict
from src.utils.preprocessor import clean_text
from src.pipeline.toxicity_model import load_model, predict_toxicity
from src.pipeline.emotion_model import get_negative_emotion_score
from src.pipeline.impact_scorer import score_comment, ImpactResult
from src.pipeline.reply_generator import generate_safe_reply


@dataclass
class AnalysisOutput:
    # Final output object returned to the UI or API caller.
    # Contains all scores, labels, and generated content for a comment.
    original_text: str
    clean_text: str
    toxicity_score: float
    negative_emotion_score: float
    impact_score: float
    impact_category: str
    top_emotion: str
    suggestion: str
    safe_reply: str
    all_emotions: dict

    def to_dict(self) -> dict:
        return asdict(self)


class ToxicCommentAnalyzer:
    """
    End-to-end analyzer for toxic comment detection and mental health impact.

    Loads all models once at initialization and reuses them for predictions.
    This avoids reloading models on every request — critical for API performance.

    Usage:
        analyzer = ToxicCommentAnalyzer()
        result = analyzer.analyze("You are useless")
    """

    def __init__(self):
        print("Initializing ToxicCommentAnalyzer...")
        # Load toxicity model from disk (trained LR pipeline)
        self.toxicity_pipeline = load_model()
        # Emotion model is lazy-loaded on first call via lru_cache in emotion_model.py
        print("Analyzer ready.")

    def analyze(self, text: str) -> AnalysisOutput:
        """
        Run the full pipeline on a single input comment.

        Pipeline steps:
          1. Clean text
          2. Predict toxicity score
          3. Get emotion scores
          4. Calculate impact score + category
          5. Generate safe reply

        Args:
            text: Raw comment string from the user.

        Returns:
            AnalysisOutput with all results populated.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        # Step 1: Preprocess
        processed = clean_text(text)

        # Step 2: Toxicity prediction
        toxicity_score = predict_toxicity(processed, self.toxicity_pipeline)

        # Step 3: Emotion analysis (uses raw text for better context)
        neg_emotion_score, top_emotion, all_emotions = get_negative_emotion_score(text)

        # Step 4: Impact scoring
        impact_result: ImpactResult = score_comment(
            toxicity_score=toxicity_score,
            negative_emotion_score=neg_emotion_score,
            top_emotion=top_emotion,
            all_emotions=all_emotions,
        )

        # Step 5: Generate safe reply
        safe_reply = generate_safe_reply(text, impact_result.category)

        return AnalysisOutput(
            original_text=text,
            clean_text=processed,
            toxicity_score=toxicity_score,
            negative_emotion_score=neg_emotion_score,
            impact_score=impact_result.impact_score,
            impact_category=impact_result.category,
            top_emotion=top_emotion,
            suggestion=impact_result.suggestion,
            safe_reply=safe_reply,
            all_emotions=all_emotions,
        )
