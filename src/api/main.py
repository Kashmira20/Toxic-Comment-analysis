# src/api/main.py
# FastAPI backend that exposes the analyzer as a REST API.
# Run with: uvicorn src.api.main:app --reload --port 8000

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ConfigDict
from contextlib import asynccontextmanager
from typing import Optional
import time
from src.analyzer import ToxicCommentAnalyzer

# Pydantic Models


class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The comment text to analyze",
        example="You are completely useless and nobody likes you.",
    )


class AnalyzeResponse(BaseModel):
    original_text: str
    toxicity_score: float
    negative_emotion_score: float
    impact_score: float
    impact_category: str
    top_emotion: str
    suggestion: str
    safe_reply: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    # ConfigDict suppresses the Pydantic warning about field names
    # starting with "model_" conflicting with protected namespaces.
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


# App Setup

# Store analyzer in app state — initialized once on startup
analyzer_instance: Optional[ToxicCommentAnalyzer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load models
    global analyzer_instance
    print("Loading models on startup...")
    analyzer_instance = ToxicCommentAnalyzer()
    print("API ready.")
    yield
    # Shutdown: cleanup if needed
    print("Shutting down.")


app = FastAPI(
    title="Toxic Comment & Mental Health Impact Analyzer",
    description="Detects toxic comments, analyzes emotional impact, and suggests safe responses.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins for development. Restrict in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
# Routes


@app.get("/", response_class=HTMLResponse)
def root():
    """
    Error explained
    Landing page shown when you open http://localhost:8000 in a browser.
    Explains available endpoints so the browser does not show a 404.
    """
    return """
    <html>
      <head><title>Toxic Analyzer API</title></head>
      <body style="font-family: sans-serif; max-width: 600px; margin: 60px auto; color: #333;">
        <h2>Toxic Comment &amp; Mental Health Impact Analyzer</h2>
        <p>The API is running. Use the links below:</p>
        <ul>
          <li><a href="/docs">/docs</a> — Interactive Swagger UI (test endpoints here)</li>
          <li><a href="/redoc">/redoc</a> — ReDoc API documentation</li>
          <li><a href="/health">/health</a> — Check if models are loaded</li>
        </ul>
        <h3>Quick test</h3>
        <pre style="background:#f4f4f4; padding:12px; border-radius:6px;">
POST /analyze
Content-Type: application/json

{"text": "You are completely useless."}</pre>
      </body>
    </html>
    """


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check if the API and models are ready."""
    return HealthResponse(status="ok", model_loaded=analyzer_instance is not None)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_comment(request: AnalyzeRequest):
    """
    Analyze a comment for toxicity, emotional impact, and generate a safe reply.
    Returns scores, category, suggestion, and an AI-generated response.
    """
    if analyzer_instance is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Try again in a moment."
        )

    start = time.time()

    try:
        result = analyzer_instance.analyze(request.text)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    elapsed_ms = round((time.time() - start) * 1000, 2)

    return AnalyzeResponse(
        original_text=result.original_text,
        toxicity_score=result.toxicity_score,
        negative_emotion_score=result.negative_emotion_score,
        impact_score=result.impact_score,
        impact_category=result.impact_category,
        top_emotion=result.top_emotion,
        suggestion=result.suggestion,
        safe_reply=result.safe_reply,
        processing_time_ms=elapsed_ms,
    )
