"""
Recursive Crawler module for iteratively searching through referenced papers.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Set, Optional
from dataclasses import dataclass, field
import json
import hashlib

from .search_engine import AcademicSearchEngine, SearchResult
from .paper_downloader import PaperDownloader
from .reference_extractor import Reference

logger = logging.getLogger(__name__)


@dataclass
class CrawlNode:
    """Represents a node in the citation graph."""
    paper_path: str
    depth: int
    search_result: Optional[SearchResult] = None
    parent_paper: Optional[str] = None
    children: List[str] = field(default_factory=list)


class RecursiveCrawler:
    """Manages recursive crawling through academic paper citations."""

    def __init__(
        self,
        search_engine: Optional[AcademicSearchEngine] = None,
        paper_downloader: Optional[PaperDownloader] = None,
        max_depth: int = 3,
        max_papers_per_level: int = 5,
        download_dir: str = "data/papers",
        results_dir: str = "data/results"
    ):
        """
        Initialize recursive crawler.

        Args:
            search_engine: AcademicSearchEngine instance
            paper_downloader: PaperDownloader instance
            max_depth: Maximum recursion depth
            max_papers_per_level: Maximum papers to download per level
            download_dir: Directory for downloaded papers
            results_dir: Directory for saving results
        """
        self.search_engine = search_engine or AcademicSearchEngine()
        self.paper_downloader = paper_downloader or PaperDownloader(download_dir=download_dir)

        self.max_depth = max_depth
        self.max_papers_per_level = max_papers_per_level
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Track processed papers to avoid duplicates
        self.processed_papers: Set[str] = set()
        self.crawl_graph: Dict[str, CrawlNode] = {}

        logger.info(f"Initialized RecursiveCrawler (max_depth={max_depth}, max_papers_per_level={max_papers_per_level})")

    def crawl(
        self,
        initial_paper: Path,
        key_terms: List[str],
        session_name: Optional[str] = None
    ) -> Dict[str, CrawlNode]:
        """
        Start recursive crawl from an initial paper.

        Args:
            initial_paper: Path to the initial PDF paper
            key_terms: List of key terms to search for
            session_name: Optional name for this crawl session

        Returns:
            Dictionary mapping paper paths to CrawlNodes
        """
        initial_paper = Path(initial_paper)

        if session_name is None:
            session_name = f"crawl_{initial_paper.stem}"

        logger.info(f"Starting crawl session: {session_name}")
        logger.info(f"Initial paper: {initial_paper}")
        logger.info(f"Key terms: {key_terms}")

        # Reset state
        self.processed_papers.clear()
        self.crawl_graph.clear()

        # Start recursive crawl
        self._crawl_recursive(initial_paper, key_terms, depth=0)

        # Save results
        self._save_crawl_results(session_name)

        logger.info(f"Crawl completed. Processed {len(self.processed_papers)} papers")
        return self.crawl_graph

    def _crawl_recursive(
        self,
        paper_path: Path,
        key_terms: List[str],
        depth: int,
        parent_paper: Optional[str] = None
    ):
        """
        Recursively crawl through papers.

        Args:
            paper_path: Path to current paper
            key_terms: Key terms to search for
            depth: Current depth in recursion
            parent_paper: Path to parent paper
        """
        paper_path = Path(paper_path)
        paper_key = str(paper_path.absolute())

        # Check if already processed
        if paper_key in self.processed_papers:
            logger.info(f"Skipping already processed paper: {paper_path.name}")
            return

        # Check depth limit
        if depth > self.max_depth:
            logger.info(f"Reached max depth ({self.max_depth}), stopping recursion")
            return

        logger.info(f"Processing paper at depth {depth}: {paper_path.name}")

        # Search the paper
        try:
            search_result = self.search_engine.search_paper(paper_path, key_terms)
        except Exception as e:
            logger.error(f"Failed to search paper {paper_path}: {e}")
            return

        # Create crawl node
        node = CrawlNode(
            paper_path=paper_key,
            depth=depth,
            search_result=search_result,
            parent_paper=parent_paper
        )
        self.crawl_graph[paper_key] = node

        # Mark as processed
        self.processed_papers.add(paper_key)

        # Save individual result
        self._save_paper_result(paper_path.stem, search_result, depth)

        # Stop if we're at max depth
        if depth >= self.max_depth:
            logger.info(f"Reached max depth ({self.max_depth}), not downloading references")
            return

        # Download and process references
        references = search_result.references[:self.max_papers_per_level]

        if not references:
            logger.info("No references found to process")
            return

        logger.info(f"Attempting to download {len(references)} references from depth {depth}")

        # Download referenced papers
        downloaded_papers = self.paper_downloader.download_papers(
            references,
            max_papers=self.max_papers_per_level
        )

        # Recursively process downloaded papers
        for ref_paper_path in downloaded_papers:
            node.children.append(str(ref_paper_path.absolute()))

            self._crawl_recursive(
                ref_paper_path,
                key_terms,
                depth=depth + 1,
                parent_paper=paper_key
            )

    def _save_paper_result(self, paper_name: str, result: SearchResult, depth: int):
        """Save individual paper result."""
        filename = f"{paper_name}_depth{depth}_result.json"
        filepath = self.results_dir / filename

        try:
            with open(filepath, 'w') as f:
                json.dump(self.search_engine._export_json(result), f, indent=2)

            logger.info(f"Saved result to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save result: {e}")

    def _save_crawl_results(self, session_name: str):
        """Save overall crawl results."""
        # Save graph structure
        graph_file = self.results_dir / f"{session_name}_graph.json"

        graph_data = {
            'session_name': session_name,
            'num_papers': len(self.crawl_graph),
            'max_depth': self.max_depth,
            'nodes': []
        }

        for paper_key, node in self.crawl_graph.items():
            graph_data['nodes'].append({
                'paper_path': node.paper_path,
                'paper_name': Path(node.paper_path).name,
                'depth': node.depth,
                'parent': node.parent_paper,
                'children': node.children,
                'num_references': len(node.search_result.references) if node.search_result else 0
            })

        try:
            with open(graph_file, 'w') as f:
                json.dump(graph_data, f, indent=2)

            logger.info(f"Saved crawl graph to {graph_file}")
        except Exception as e:
            logger.error(f"Failed to save crawl graph: {e}")

        # Generate summary report
        self._generate_summary_report(session_name)

    def _generate_summary_report(self, session_name: str):
        """Generate a summary report of the crawl."""
        report_file = self.results_dir / f"{session_name}_summary.md"

        lines = []
        lines.append(f"# Crawl Summary: {session_name}")
        lines.append("")
        lines.append(f"- Total papers processed: {len(self.crawl_graph)}")
        lines.append(f"- Maximum depth reached: {max(node.depth for node in self.crawl_graph.values())}")
        lines.append("")

        # Group by depth
        by_depth = {}
        for node in self.crawl_graph.values():
            if node.depth not in by_depth:
                by_depth[node.depth] = []
            by_depth[node.depth].append(node)

        lines.append("## Papers by Depth")
        for depth in sorted(by_depth.keys()):
            nodes = by_depth[depth]
            lines.append(f"\n### Depth {depth} ({len(nodes)} papers)")
            for node in nodes:
                paper_name = Path(node.paper_path).name
                num_refs = len(node.search_result.references) if node.search_result else 0
                lines.append(f"- {paper_name} ({num_refs} references)")

        lines.append("")

        # Aggregate term analysis
        lines.append("## Aggregated Term Analysis")
        all_similar_terms = {}

        for node in self.crawl_graph.values():
            if node.search_result and node.search_result.similar_terms:
                for key_term, similar in node.search_result.similar_terms.items():
                    if key_term not in all_similar_terms:
                        all_similar_terms[key_term] = {}

                    for term, score in similar:
                        if term not in all_similar_terms[key_term]:
                            all_similar_terms[key_term][term] = []
                        all_similar_terms[key_term][term].append(score)

        for key_term, similar_dict in all_similar_terms.items():
            lines.append(f"\n### Most common terms similar to '{key_term}' across all papers:")
            # Average scores and sort
            avg_scores = [(term, sum(scores) / len(scores))
                         for term, scores in similar_dict.items()]
            avg_scores.sort(key=lambda x: (len(similar_dict[x[0]]), x[1]), reverse=True)

            for term, avg_score in avg_scores[:15]:
                occurrences = len(similar_dict[term])
                lines.append(f"- {term} (found in {occurrences} papers, avg similarity: {avg_score:.3f})")

        lines.append("")

        try:
            with open(report_file, 'w') as f:
                f.write('\n'.join(lines))

            logger.info(f"Saved summary report to {report_file}")
        except Exception as e:
            logger.error(f"Failed to save summary report: {e}")

    def get_all_similar_terms(self) -> Dict[str, List[tuple]]:
        """
        Get aggregated similar terms across all processed papers.

        Returns:
            Dictionary mapping key terms to list of (term, avg_score) tuples
        """
        all_similar_terms = {}

        for node in self.crawl_graph.values():
            if node.search_result and node.search_result.similar_terms:
                for key_term, similar in node.search_result.similar_terms.items():
                    if key_term not in all_similar_terms:
                        all_similar_terms[key_term] = {}

                    for term, score in similar:
                        if term not in all_similar_terms[key_term]:
                            all_similar_terms[key_term][term] = []
                        all_similar_terms[key_term][term].append(score)

        # Convert to sorted lists
        result = {}
        for key_term, similar_dict in all_similar_terms.items():
            avg_scores = [(term, sum(scores) / len(scores))
                         for term, scores in similar_dict.items()]
            avg_scores.sort(key=lambda x: x[1], reverse=True)
            result[key_term] = avg_scores

        return result
