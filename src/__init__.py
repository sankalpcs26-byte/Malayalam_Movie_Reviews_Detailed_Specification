"""
Malayalam Movie Review Sentiment Polarity & Morphological Profiler.

Package layout:
    ingestion:  Defensive CSV reading, validation, clean export, audit logging.
    analyzer:   MovieReviewSentimentClassifier, NumPy and Pandas analytics.
    visualizer: Matplotlib, Seaborn, and standalone interactive Plotly HTML output.
    rag:        Pure-NumPy BM25 + character n-gram hybrid retrieval engine.
    web_app:    Local HTTP Studio UI for live profiling and RAG exploration.
"""

from src.analyzer import MovieReviewSentimentClassifier
from src.ingestion import run_ingestion
from src.rag import MalayalamReviewRAG

__version__ = "1.0.0"
__all__ = [
    "MovieReviewSentimentClassifier",
    "MalayalamReviewRAG",
    "run_ingestion",
]
