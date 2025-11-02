"""
Reference Extractor module for parsing citations from academic papers.
"""

import logging
import re
from typing import List, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Reference:
    """Represents a bibliographic reference."""
    raw_text: str
    title: Optional[str] = None
    authors: Optional[List[str]] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    citation_type: Optional[str] = None


class ReferenceExtractor:
    """Extracts and parses references from academic papers."""

    def __init__(self):
        """Initialize reference extractor."""
        # Common reference section headers
        self.reference_headers = [
            r'References',
            r'Bibliography',
            r'Works Cited',
            r'Literature Cited',
            r'Citations'
        ]

        # Patterns for extracting reference information
        self.doi_pattern = re.compile(r'10\.\d{4,}/[^\s]+')
        self.year_pattern = re.compile(r'\b(19|20)\d{2}\b')
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')

    def extract_references(self, text: str, pages: Optional[List[str]] = None) -> List[Reference]:
        """
        Extract references from paper text.

        Args:
            text: Full text of the paper
            pages: Optional list of page texts (for better reference section detection)

        Returns:
            List of Reference objects
        """
        # Find reference section
        ref_section = self._find_reference_section(text, pages)

        if not ref_section:
            logger.warning("Could not find reference section")
            return []

        # Split into individual references
        raw_references = self._split_references(ref_section)

        # Parse each reference
        references = []
        for raw_ref in raw_references:
            ref = self._parse_reference(raw_ref)
            if ref:
                references.append(ref)

        logger.info(f"Extracted {len(references)} references")
        return references

    def _find_reference_section(self, text: str, pages: Optional[List[str]] = None) -> Optional[str]:
        """
        Find the reference section in the paper.

        Args:
            text: Full text
            pages: Optional page texts

        Returns:
            Text of the reference section
        """
        # Try to find reference header
        for header in self.reference_headers:
            # Look for header at start of line
            pattern = re.compile(r'^\s*' + header + r'\s*$', re.MULTILINE | re.IGNORECASE)
            match = pattern.search(text)

            if match:
                # Extract everything after the header
                ref_start = match.end()

                # Try to find where references end (common section after references)
                end_markers = [
                    r'\n\s*Appendix',
                    r'\n\s*Supplementary',
                    r'\n\s*Acknowledgments',
                    r'\n\s*Acknowledgements'
                ]

                ref_end = len(text)
                for marker in end_markers:
                    end_match = re.search(marker, text[ref_start:], re.IGNORECASE)
                    if end_match:
                        ref_end = ref_start + end_match.start()
                        break

                return text[ref_start:ref_end]

        # If we have pages, try to find references in last few pages
        if pages:
            # Check last 20% of pages
            start_page = int(len(pages) * 0.8)
            last_pages = '\n\n'.join(pages[start_page:])

            for header in self.reference_headers:
                pattern = re.compile(r'^\s*' + header + r'\s*$', re.MULTILINE | re.IGNORECASE)
                match = pattern.search(last_pages)
                if match:
                    return last_pages[match.end():]

        return None

    def _split_references(self, ref_section: str) -> List[str]:
        """
        Split reference section into individual references.

        Args:
            ref_section: Text of reference section

        Returns:
            List of individual reference strings
        """
        references = []

        # Try splitting by common patterns
        # Pattern 1: [1], [2], etc.
        if re.search(r'\[\d+\]', ref_section):
            refs = re.split(r'\n\s*\[\d+\]\s*', ref_section)
            references = [ref.strip() for ref in refs if ref.strip()]

        # Pattern 2: 1., 2., etc.
        elif re.search(r'^\s*\d+\.\s+', ref_section, re.MULTILINE):
            refs = re.split(r'\n\s*\d+\.\s+', ref_section)
            references = [ref.strip() for ref in refs if ref.strip()]

        # Pattern 3: Author, Year at start of line
        elif re.search(r'^\s*[A-Z][a-z]+.*?\b(19|20)\d{2}\b', ref_section, re.MULTILINE):
            # Split on new lines that start with capital letter
            lines = ref_section.split('\n')
            current_ref = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check if this is likely a new reference
                if re.match(r'^[A-Z]', line) and current_ref:
                    references.append(' '.join(current_ref))
                    current_ref = [line]
                else:
                    current_ref.append(line)

            if current_ref:
                references.append(' '.join(current_ref))

        # Fallback: split by double newlines
        else:
            refs = re.split(r'\n\s*\n', ref_section)
            references = [ref.strip() for ref in refs if ref.strip()]

        return references

    def _parse_reference(self, raw_ref: str) -> Optional[Reference]:
        """
        Parse a single reference string.

        Args:
            raw_ref: Raw reference text

        Returns:
            Reference object or None
        """
        if len(raw_ref) < 20:  # Too short to be a valid reference
            return None

        ref = Reference(raw_text=raw_ref)

        # Extract DOI
        doi_match = self.doi_pattern.search(raw_ref)
        if doi_match:
            ref.doi = doi_match.group()

        # Extract year
        year_match = self.year_pattern.search(raw_ref)
        if year_match:
            try:
                ref.year = int(year_match.group())
            except:
                pass

        # Extract URL
        url_match = self.url_pattern.search(raw_ref)
        if url_match:
            ref.url = url_match.group()

        # Try to extract title (heuristic: text in quotes or after authors before year)
        # Title often appears in quotes
        title_match = re.search(r'["\'](.+?)["\']', raw_ref)
        if title_match:
            ref.title = title_match.group(1)
        else:
            # Try to extract title as text before year
            if ref.year:
                year_pos = raw_ref.find(str(ref.year))
                before_year = raw_ref[:year_pos].strip()

                # Remove common patterns at start
                before_year = re.sub(r'^\[\d+\]\s*', '', before_year)
                before_year = re.sub(r'^\d+\.\s*', '', before_year)

                # Title is often after first period or comma
                parts = re.split(r'[.,]\s+', before_year, maxsplit=2)
                if len(parts) >= 2:
                    ref.title = parts[1].strip()
                elif len(parts) == 1 and len(parts[0]) > 10:
                    ref.title = parts[0].strip()

        # Try to extract authors (usually at the beginning)
        author_text = raw_ref.split('.')[0] if '.' in raw_ref else raw_ref[:100]
        author_text = re.sub(r'^\[\d+\]\s*', '', author_text)
        author_text = re.sub(r'^\d+\.\s*', '', author_text)

        # Simple author extraction (can be improved)
        if len(author_text) < 200:  # Reasonable author length
            authors = []
            # Split by 'and' or commas
            author_parts = re.split(r',\s*and\s+|,\s+|\s+and\s+', author_text)
            for part in author_parts[:5]:  # Max 5 authors
                part = part.strip()
                if part and len(part) < 50:  # Reasonable name length
                    authors.append(part)
            if authors:
                ref.authors = authors

        return ref

    def extract_dois(self, references: List[Reference]) -> List[str]:
        """
        Extract DOIs from references.

        Args:
            references: List of Reference objects

        Returns:
            List of DOI strings
        """
        return [ref.doi for ref in references if ref.doi]

    def extract_titles(self, references: List[Reference]) -> List[str]:
        """
        Extract titles from references.

        Args:
            references: List of Reference objects

        Returns:
            List of title strings
        """
        return [ref.title for ref in references if ref.title]
