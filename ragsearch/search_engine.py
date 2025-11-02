"""
Search Engine module - Core logic for academic paper search and analysis.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from .pdf_parser import PDFParser
from .nlp_analyzer import NLPAnalyzer
from .reference_extractor import ReferenceExtractor, Reference

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Results from searching a paper."""
    paper_path: str
    key_terms: List[str]
    term_contexts: Dict[str, List[Dict]]
    similar_terms: Dict[str, List[tuple]]
    top_terms: List[tuple]
    references: List[Reference]
    metadata: Dict[str, Any]


class AcademicSearchEngine:
    """Core search engine for academic papers."""

    def __init__(
        self,
        nlp_method: str = "tfidf",
        pdf_method: str = "pdfplumber",
        top_terms: int = 50,
        similar_terms_per_key: int = 20
    ):
        """
        Initialize search engine.

        Args:
            nlp_method: NLP method ('tfidf' or 'sentence_transformers')
            pdf_method: PDF extraction method ('pdfplumber' or 'pypdf2')
            top_terms: Number of top terms to extract
            similar_terms_per_key: Number of similar terms to find per key term
        """
        self.pdf_parser = PDFParser(method=pdf_method)
        self.nlp_analyzer = NLPAnalyzer(method=nlp_method)
        self.ref_extractor = ReferenceExtractor()

        self.top_terms = top_terms
        self.similar_terms_per_key = similar_terms_per_key

        logger.info(f"Initialized AcademicSearchEngine with {nlp_method} NLP and {pdf_method} PDF parsing")

    def search_paper(self, paper_path: Path, key_terms: List[str]) -> SearchResult:
        """
        Search a paper for key terms and extract related information.

        Args:
            paper_path: Path to PDF paper
            key_terms: List of key terms to search for

        Returns:
            SearchResult object with all findings
        """
        paper_path = Path(paper_path)
        logger.info(f"Searching paper: {paper_path}")
        logger.info(f"Key terms: {key_terms}")

        # Extract text from PDF
        logger.info("Extracting text from PDF...")
        extracted = self.pdf_parser.extract_text(paper_path)
        text = extracted['text']
        pages = extracted['pages']
        metadata = extracted['metadata']

        logger.info(f"Extracted {len(text)} characters from {len(pages)} pages")

        # Search for key terms in context
        logger.info("Searching for key terms in context...")
        term_contexts = self.nlp_analyzer.search_key_terms(key_terms, text)

        for term, contexts in term_contexts.items():
            logger.info(f"Found '{term}' {len(contexts)} times")

        # Find similar/related terms
        logger.info("Finding similar and related terms...")
        similar_terms = self.nlp_analyzer.find_similar_terms(
            key_terms, text, top_n=self.similar_terms_per_key
        )

        # Extract top terms from document
        logger.info("Extracting top terms from document...")
        top_document_terms = self.nlp_analyzer.extract_terms(text, top_n=self.top_terms)

        # Extract references
        logger.info("Extracting references...")
        references = self.ref_extractor.extract_references(text, pages)
        logger.info(f"Found {len(references)} references")

        # Build result
        result = SearchResult(
            paper_path=str(paper_path),
            key_terms=key_terms,
            term_contexts=term_contexts,
            similar_terms=similar_terms,
            top_terms=top_document_terms,
            references=references,
            metadata=metadata
        )

        return result

    def analyze_paper(self, paper_path: Path, top_n: int = 50) -> Dict[str, Any]:
        """
        Analyze a paper without specific key terms (exploratory analysis).

        Args:
            paper_path: Path to PDF paper
            top_n: Number of top terms to extract

        Returns:
            Dictionary with analysis results
        """
        paper_path = Path(paper_path)
        logger.info(f"Analyzing paper: {paper_path}")

        # Extract text
        extracted = self.pdf_parser.extract_text(paper_path)
        text = extracted['text']
        pages = extracted['pages']
        metadata = extracted['metadata']

        # Extract top terms
        top_terms = self.nlp_analyzer.extract_terms(text, top_n=top_n)

        # Extract references
        references = self.ref_extractor.extract_references(text, pages)

        return {
            'paper_path': str(paper_path),
            'metadata': metadata,
            'num_pages': len(pages),
            'num_chars': len(text),
            'top_terms': top_terms,
            'num_references': len(references),
            'references': references
        }

    def export_results(self, result: SearchResult, output_format: str = "json") -> str:
        """
        Export search results to various formats.

        Args:
            result: SearchResult object
            output_format: Output format ('json', 'text', 'markdown')

        Returns:
            Formatted string
        """
        if output_format == "json":
            return self._export_json(result)
        elif output_format == "markdown":
            return self._export_markdown(result)
        else:
            return self._export_text(result)

    def _export_json(self, result: SearchResult) -> str:
        """Export as JSON."""
        import json

        # Convert result to dict
        result_dict = asdict(result)

        # Convert Reference objects to dicts
        result_dict['references'] = [
            {
                'raw_text': ref.raw_text,
                'title': ref.title,
                'authors': ref.authors,
                'year': ref.year,
                'doi': ref.doi,
                'url': ref.url
            }
            for ref in result.references
        ]

        return json.dumps(result_dict, indent=2)

    def _export_markdown(self, result: SearchResult) -> str:
        """Export as Markdown."""
        lines = []
        lines.append(f"# Search Results: {Path(result.paper_path).name}")
        lines.append("")

        # Key terms
        lines.append("## Key Terms Searched")
        for term in result.key_terms:
            count = len(result.term_contexts.get(term, []))
            lines.append(f"- **{term}** (found {count} times)")
        lines.append("")

        # Similar terms
        lines.append("## Similar/Related Terms")
        for key_term, similar in result.similar_terms.items():
            lines.append(f"\n### Similar to '{key_term}':")
            for term, score in similar[:10]:
                lines.append(f"- {term} (similarity: {score:.3f})")
        lines.append("")

        # Top terms
        lines.append("## Top Terms in Document")
        for term, score in result.top_terms[:20]:
            lines.append(f"- {term} ({score:.3f})")
        lines.append("")

        # References
        lines.append(f"## References ({len(result.references)} found)")
        for i, ref in enumerate(result.references[:10], 1):
            title = ref.title or "Unknown title"
            year = ref.year or "Unknown year"
            lines.append(f"\n{i}. **{title}** ({year})")
            if ref.authors:
                lines.append(f"   Authors: {', '.join(ref.authors[:3])}")
            if ref.doi:
                lines.append(f"   DOI: {ref.doi}")
        lines.append("")

        return "\n".join(lines)

    def _export_text(self, result: SearchResult) -> str:
        """Export as plain text."""
        lines = []
        lines.append(f"Search Results: {Path(result.paper_path).name}")
        lines.append("=" * 60)
        lines.append("")

        # Key terms
        lines.append("KEY TERMS:")
        for term in result.key_terms:
            count = len(result.term_contexts.get(term, []))
            lines.append(f"  - {term}: found {count} times")
        lines.append("")

        # Similar terms
        lines.append("SIMILAR TERMS:")
        for key_term, similar in result.similar_terms.items():
            lines.append(f"\n  Similar to '{key_term}':")
            for term, score in similar[:10]:
                lines.append(f"    - {term} ({score:.3f})")
        lines.append("")

        # Top terms
        lines.append("TOP TERMS:")
        for term, score in result.top_terms[:20]:
            lines.append(f"  - {term} ({score:.3f})")
        lines.append("")

        # References
        lines.append(f"REFERENCES ({len(result.references)} found):")
        for i, ref in enumerate(result.references[:10], 1):
            title = ref.title or "Unknown"
            lines.append(f"  {i}. {title}")
        lines.append("")

        return "\n".join(lines)
