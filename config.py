"""
Configuration file for RAGsearch.
"""

import os
from pathlib import Path


class Config:
    """Configuration settings for RAGsearch."""

    # Directories
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    PAPERS_DIR = DATA_DIR / "papers"
    RESULTS_DIR = DATA_DIR / "results"

    # PDF Processing
    PDF_METHOD = os.getenv("RAGSEARCH_PDF_METHOD", "pdfplumber")  # or "pypdf2"

    # NLP Settings
    NLP_METHOD = os.getenv("RAGSEARCH_NLP_METHOD", "tfidf")  # or "sentence_transformers"
    SENTENCE_TRANSFORMER_MODEL = os.getenv(
        "RAGSEARCH_TRANSFORMER_MODEL",
        "all-MiniLM-L6-v2"
    )

    # Search Settings
    TOP_TERMS = int(os.getenv("RAGSEARCH_TOP_TERMS", "50"))
    SIMILAR_TERMS_PER_KEY = int(os.getenv("RAGSEARCH_SIMILAR_TERMS", "20"))

    # Crawler Settings
    MAX_DEPTH = int(os.getenv("RAGSEARCH_MAX_DEPTH", "3"))
    MAX_PAPERS_PER_LEVEL = int(os.getenv("RAGSEARCH_MAX_PAPERS_PER_LEVEL", "5"))
    DOWNLOAD_DELAY = float(os.getenv("RAGSEARCH_DOWNLOAD_DELAY", "2.0"))

    # Paper Downloader Settings
    USER_AGENT = os.getenv(
        "RAGSEARCH_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )

    # Logging
    LOG_LEVEL = os.getenv("RAGSEARCH_LOG_LEVEL", "INFO")

    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Create directories on import
Config.create_directories()
