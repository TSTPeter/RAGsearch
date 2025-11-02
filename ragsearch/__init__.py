"""
RAGsearch - An iterative search tool for academic papers with key-term analysis.
"""

__version__ = "0.1.0"
__author__ = "RAGsearch Team"

from .search_engine import AcademicSearchEngine
from .pdf_parser import PDFParser
from .nlp_analyzer import NLPAnalyzer
from .reference_extractor import ReferenceExtractor
from .paper_downloader import PaperDownloader
from .recursive_crawler import RecursiveCrawler

__all__ = [
    "AcademicSearchEngine",
    "PDFParser",
    "NLPAnalyzer",
    "ReferenceExtractor",
    "PaperDownloader",
    "RecursiveCrawler",
]
