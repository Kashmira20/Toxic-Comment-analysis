# src/ui/app.py
# Streamlit frontend for the Toxic Comment & Mental Health Impact Analyzer.
# Run with: streamlit run src/ui/app.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
from src.analyzer import ToxicCommentAnalyzer
from src.config import TOXICITY_MODEL_PATH

# -- Page Configuration --
st.set_page_config(
    page_title="Toxic Comment Analyzer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -- Custom CSS --
st.markdown(
    """
<style>
    .main { padding-top: 2rem; }
    .stTextArea textarea { font-size: 16px; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
    }
    .category-high {
        background: #fff5f5;
        border-left-color: #e53e3e;
        color: #c53030;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .category-medium {
        background: #fffaf0;
        border-left-color: #dd6b20;
        color: #c05621;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .category-low {
        background: #f0fff4;
        border-left-color: #38a169;
        color: #276749;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .reply-box {
        background: #eef2ff;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        border-left: 4px solid #667eea;
        font-style: italic;
        color: #2d3748;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -- Model Loading --
@st.cache_resource(show_spinner="Loading analysis models...")
def load_analyzer():
    """Load analyzer once and cache across sessions."""
    if not TOXICITY_MODEL_PATH.exists():
        return None
    return ToxicCommentAnalyzer()


def render_score_bar(label: str, score: float, color: str):
    """Render a labeled progress bar for a score."""
    st.markdown(f"**{label}**")
    st.progress(score)
    st.caption(f"Score: {score:.2f}")


def render_category_badge(category: str):
    """Render a styled impact category badge."""
    styles = {
        "High": ("category-high", "High Impact — Harmful"),
        "Medium": ("category-medium", "Medium Impact — Concerning"),
        "Low": ("category-low", "Low Impact — Safe"),
    }
    css_class, label = styles.get(category, ("category-low", "Unknown"))
    st.markdown(f'<div class="{css_class}">{label}</div>', unsafe_allow_html=True)


# -- UI Layout --
st.title("Toxic Comment & Mental Health Impact Analyzer")
st.markdown(
    "Analyze online comments for toxicity, emotional impact, and get AI-generated safe replies."
)

analyzer = load_analyzer()

if analyzer is None:
    st.error(
        "No trained model found. Please run `python train_pipeline.py` first to train the toxicity model."
    )
    st.stop()

# Input section
st.markdown("---")
st.subheader("Input Comment")

comment_input = st.text_area(
    label="Enter a comment to analyze:",
    placeholder="e.g., You are so useless and nobody wants you here.",
    height=120,
    label_visibility="collapsed",
)

example_comments = {
    "Highly Toxic": "You are pathetic and should just give up. Nobody cares about you.",
    "Mildly Negative": "This is not great work. You could have done better.",
    "Neutral / Positive": "I think there is room for improvement but overall a good effort.",
}

st.markdown("**Try an example:**")
cols = st.columns(len(example_comments))
for i, (label, text) in enumerate(example_comments.items()):
    if cols[i].button(label, use_container_width=True):
        comment_input = text

analyze_btn = st.button("Analyze Comment", type="primary", use_container_width=True)

# Analysis
if analyze_btn or comment_input:
    if not comment_input.strip():
        st.warning("Please enter a comment before analyzing.")
    else:
        with st.spinner("Analyzing..."):
            try:
                result = analyzer.analyze(comment_input)
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.stop()

        st.markdown("---")
        st.subheader("Analysis Results")

        # Row 1: Score metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            render_score_bar("Toxicity Score", result.toxicity_score, "#e53e3e")
        with col2:
            render_score_bar(
                "Negative Emotion Score", result.negative_emotion_score, "#dd6b20"
            )
        with col3:
            render_score_bar("Mental Impact Score", result.impact_score, "#667eea")

        st.markdown("---")

        # Row 2: Category + emotion + suggestion
        col_a, col_b = st.columns([1, 2])

        with col_a:
            st.markdown("**Impact Category**")
            render_category_badge(result.impact_category)
            st.markdown("")
            st.markdown(f"**Top Emotion Detected:** `{result.top_emotion}`")

        with col_b:
            st.markdown("**Recommended Action**")
            st.info(result.suggestion)

        st.markdown("---")

        # Row 3: AI safe reply
        st.subheader("AI-Generated Safe Reply")
        st.markdown(
            f'<div class="reply-box">{result.safe_reply}</div>', unsafe_allow_html=True
        )

        # Expander: emotion breakdown
        with st.expander("View Full Emotion Breakdown"):
            sorted_emotions = sorted(
                result.all_emotions.items(), key=lambda x: x[1], reverse=True
            )
            for emotion, score in sorted_emotions[:10]:
                st.markdown(f"**{emotion}**")
                st.progress(score)
                st.caption(f"{score:.4f}")

# Footer
st.markdown("---")
st.caption("Built with Scikit-learn, HuggingFace Transformers, and Streamlit.")
