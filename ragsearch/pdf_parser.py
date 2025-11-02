"""
PDF Parser module for extracting text from academic papers.
"""

import io
import logging
from pathlib import Path
from typing import Optional, Dict, Any

try:
    import PyPDF2
    import pdfplumber
except ImportError:
    PyPDF2 = None
    pdfplumber = None

logger = logging.getLogger(__name__)


class PDFParser:
    """Handles extraction of text content from PDF files."""

    def __init__(self, method: str = "pdfplumber"):
        """
        Initialize PDF parser.

        Args:
            method: Extraction method ('pdfplumber' or 'pypdf2')
        """
        self.method = method

        if method == "pdfplumber" and pdfplumber is None:
            logger.warning("pdfplumber not available, falling back to PyPDF2")
            self.method = "pypdf2"

        if method == "pypdf2" and PyPDF2 is None:
            raise ImportError("PyPDF2 is not installed. Install it with: pip install PyPDF2")

    def extract_text(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary containing:
                - text: Full text content
                - pages: List of text per page
                - metadata: PDF metadata
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Extracting text from {pdf_path}")

        if self.method == "pdfplumber":
            return self._extract_with_pdfplumber(pdf_path)
        else:
            return self._extract_with_pypdf2(pdf_path)

    def _extract_with_pdfplumber(self, pdf_path: Path) -> Dict[str, Any]:
        """Extract text using pdfplumber (better formatting preservation)."""
        pages_text = []
        metadata = {}

        with pdfplumber.open(pdf_path) as pdf:
            # Extract metadata
            if pdf.metadata:
                metadata = {k: v for k, v in pdf.metadata.items() if v}

            # Extract text from each page
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)

        full_text = "\n\n".join(pages_text)

        return {
            "text": full_text,
            "pages": pages_text,
            "metadata": metadata,
            "num_pages": len(pages_text)
        }

    def _extract_with_pypdf2(self, pdf_path: Path) -> Dict[str, Any]:
        """Extract text using PyPDF2 (fallback method)."""
        pages_text = []
        metadata = {}

        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)

            # Extract metadata
            if pdf_reader.metadata:
                metadata = {k: v for k, v in pdf_reader.metadata.items() if v}

            # Extract text from each page
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)

        full_text = "\n\n".join(pages_text)

        return {
            "text": full_text,
            "pages": pages_text,
            "metadata": metadata,
            "num_pages": len(pages_text)
        }

    def extract_text_from_bytes(self, pdf_bytes: bytes) -> Dict[str, Any]:
        """
        Extract text from PDF bytes.

        Args:
            pdf_bytes: PDF content as bytes

        Returns:
            Dictionary with extracted content
        """
        if self.method == "pdfplumber":
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                pages_text = []
                metadata = pdf.metadata or {}

                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        pages_text.append(text)

                return {
                    "text": "\n\n".join(pages_text),
                    "pages": pages_text,
                    "metadata": metadata,
                    "num_pages": len(pages_text)
                }
        else:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            pages_text = []
            metadata = pdf_reader.metadata or {}

            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)

            return {
                "text": "\n\n".join(pages_text),
                "pages": pages_text,
                "metadata": metadata,
                "num_pages": len(pages_text)
            }
