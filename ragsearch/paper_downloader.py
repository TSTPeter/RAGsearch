"""
Paper Downloader module for fetching academic papers from various sources.
"""

import logging
import time
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, List
from urllib.parse import quote

try:
    import requests
except ImportError:
    requests = None

logger = logging.getLogger(__name__)


class PaperDownloader:
    """Downloads academic papers from Google Scholar, arXiv, and other sources."""

    def __init__(self, download_dir: str = "data/papers", delay: float = 2.0):
        """
        Initialize paper downloader.

        Args:
            download_dir: Directory to save downloaded papers
            delay: Delay between requests (to be respectful to servers)
        """
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.last_request_time = 0

        if requests is None:
            raise ImportError("requests library is required. Install with: pip install requests")

    def _rate_limit(self):
        """Ensure we don't make requests too frequently."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.delay:
            time.sleep(self.delay - time_since_last)

        self.last_request_time = time.time()

    def download_by_doi(self, doi: str) -> Optional[Path]:
        """
        Download paper using DOI.

        Args:
            doi: Digital Object Identifier

        Returns:
            Path to downloaded PDF or None
        """
        logger.info(f"Attempting to download paper with DOI: {doi}")

        # Try Sci-Hub (note: legal status varies by jurisdiction)
        # This is for educational purposes
        scihub_urls = [
            f"https://sci-hub.se/{doi}",
            f"https://sci-hub.st/{doi}",
        ]

        for url in scihub_urls:
            try:
                pdf_path = self._download_pdf(url, f"doi_{doi}")
                if pdf_path:
                    return pdf_path
            except Exception as e:
                logger.debug(f"Failed to download from {url}: {e}")

        # Try DOI.org redirect
        try:
            pdf_path = self._download_from_doi_org(doi)
            if pdf_path:
                return pdf_path
        except Exception as e:
            logger.debug(f"Failed to download via DOI.org: {e}")

        logger.warning(f"Could not download paper with DOI: {doi}")
        return None

    def download_by_title(self, title: str) -> Optional[Path]:
        """
        Download paper by searching for its title.

        Args:
            title: Paper title

        Returns:
            Path to downloaded PDF or None
        """
        logger.info(f"Attempting to download paper: {title}")

        # Try arXiv search
        arxiv_result = self._search_arxiv(title)
        if arxiv_result:
            return arxiv_result

        # Try searching Google Scholar and extracting PDF link
        scholar_result = self._search_google_scholar(title)
        if scholar_result:
            return scholar_result

        logger.warning(f"Could not download paper: {title}")
        return None

    def _search_arxiv(self, title: str) -> Optional[Path]:
        """Search and download from arXiv."""
        try:
            self._rate_limit()

            # arXiv API search
            search_url = f"http://export.arxiv.org/api/query?search_query=ti:{quote(title)}&max_results=1"

            response = requests.get(search_url, timeout=30)
            if response.status_code != 200:
                return None

            # Parse response to get PDF link
            if 'arxiv.org/abs/' in response.text:
                # Extract arXiv ID
                import re
                match = re.search(r'arxiv\.org/abs/(\d+\.\d+)', response.text)
                if match:
                    arxiv_id = match.group(1)
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

                    logger.info(f"Found arXiv paper: {arxiv_id}")
                    return self._download_pdf(pdf_url, f"arxiv_{arxiv_id}")

        except Exception as e:
            logger.debug(f"arXiv search failed: {e}")

        return None

    def _search_google_scholar(self, title: str) -> Optional[Path]:
        """
        Search Google Scholar for paper.

        Note: This is a basic implementation. Google Scholar blocking may occur.
        Consider using scholarly library or other APIs for production use.
        """
        try:
            self._rate_limit()

            # Google Scholar search (basic - may be blocked)
            search_url = f"https://scholar.google.com/scholar?q={quote(title)}"

            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            response = requests.get(search_url, headers=headers, timeout=30)

            if response.status_code == 200:
                # Look for PDF links in the response
                import re
                pdf_links = re.findall(r'(https?://[^\s<>"]+?\.pdf)', response.text)

                for pdf_link in pdf_links[:3]:  # Try first 3 PDF links
                    try:
                        result = self._download_pdf(pdf_link, f"scholar_{hashlib.md5(title.encode()).hexdigest()[:8]}")
                        if result:
                            return result
                    except:
                        continue

        except Exception as e:
            logger.debug(f"Google Scholar search failed: {e}")

        return None

    def _download_from_doi_org(self, doi: str) -> Optional[Path]:
        """Try to download by following DOI.org redirect."""
        try:
            self._rate_limit()

            url = f"https://doi.org/{doi}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            response = requests.get(url, headers=headers, allow_redirects=True, timeout=30)

            # Check if we got a PDF
            if 'application/pdf' in response.headers.get('Content-Type', ''):
                filename = f"doi_{doi.replace('/', '_')}.pdf"
                filepath = self.download_dir / filename

                with open(filepath, 'wb') as f:
                    f.write(response.content)

                logger.info(f"Downloaded PDF to {filepath}")
                return filepath

        except Exception as e:
            logger.debug(f"DOI.org download failed: {e}")

        return None

    def _download_pdf(self, url: str, identifier: str) -> Optional[Path]:
        """
        Download PDF from URL.

        Args:
            url: URL to download from
            identifier: Identifier for filename

        Returns:
            Path to downloaded file or None
        """
        try:
            self._rate_limit()

            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            response = requests.get(url, headers=headers, timeout=60, stream=True)

            if response.status_code == 200:
                # Check if content is PDF
                content_type = response.headers.get('Content-Type', '')
                if 'pdf' in content_type.lower() or url.endswith('.pdf'):
                    # Save file
                    filename = f"{identifier}.pdf"
                    filepath = self.download_dir / filename

                    with open(filepath, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)

                    # Verify it's a PDF
                    if self._is_valid_pdf(filepath):
                        logger.info(f"Downloaded PDF to {filepath}")
                        return filepath
                    else:
                        filepath.unlink()  # Delete invalid file
                        logger.warning("Downloaded file is not a valid PDF")

        except Exception as e:
            logger.debug(f"Download failed from {url}: {e}")

        return None

    def _is_valid_pdf(self, filepath: Path) -> bool:
        """Check if file is a valid PDF."""
        try:
            with open(filepath, 'rb') as f:
                header = f.read(4)
                return header == b'%PDF'
        except:
            return False

    def download_papers(self, references: List[Dict[str, Any]], max_papers: int = 10) -> List[Path]:
        """
        Download multiple papers from references.

        Args:
            references: List of reference dictionaries (with 'doi', 'title', etc.)
            max_papers: Maximum number of papers to download

        Returns:
            List of paths to downloaded papers
        """
        downloaded = []

        for i, ref in enumerate(references[:max_papers]):
            logger.info(f"Downloading paper {i+1}/{min(len(references), max_papers)}")

            # Try DOI first
            if isinstance(ref, dict) and ref.get('doi'):
                result = self.download_by_doi(ref['doi'])
                if result:
                    downloaded.append(result)
                    continue

            # Try title
            if isinstance(ref, dict) and ref.get('title'):
                result = self.download_by_title(ref['title'])
                if result:
                    downloaded.append(result)
            elif hasattr(ref, 'doi') and ref.doi:
                result = self.download_by_doi(ref.doi)
                if result:
                    downloaded.append(result)
            elif hasattr(ref, 'title') and ref.title:
                result = self.download_by_title(ref.title)
                if result:
                    downloaded.append(result)

        logger.info(f"Downloaded {len(downloaded)} out of {min(len(references), max_papers)} papers")
        return downloaded
