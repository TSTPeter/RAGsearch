#!/usr/bin/env python3
"""
Main CLI application for RAGsearch - Academic Paper Search Tool
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from .search_engine import AcademicSearchEngine
from .paper_downloader import PaperDownloader
from .recursive_crawler import RecursiveCrawler


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def cmd_search(args):
    """Handle search command."""
    print(f"Searching paper: {args.paper}")
    print(f"Key terms: {args.terms}")
    print()

    # Initialize search engine
    engine = AcademicSearchEngine(
        nlp_method=args.nlp_method,
        pdf_method=args.pdf_method
    )

    # Search the paper
    result = engine.search_paper(Path(args.paper), args.terms)

    # Display results
    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)

    # Key term occurrences
    print("\nKEY TERM OCCURRENCES:")
    for term in result.key_terms:
        count = len(result.term_contexts.get(term, []))
        print(f"  - '{term}': {count} times")

    # Similar terms
    print("\nSIMILAR/RELATED TERMS:")
    for key_term, similar in result.similar_terms.items():
        print(f"\n  Similar to '{key_term}':")
        for term, score in similar[:10]:
            print(f"    - {term} (similarity: {score:.3f})")

    # Top terms
    print("\nTOP TERMS IN DOCUMENT:")
    for term, score in result.top_terms[:15]:
        print(f"  - {term} ({score:.3f})")

    # References
    print(f"\nREFERENCES FOUND: {len(result.references)}")
    for i, ref in enumerate(result.references[:5], 1):
        title = ref.title or "Unknown title"
        print(f"  {i}. {title}")
        if ref.year:
            print(f"     Year: {ref.year}")
        if ref.doi:
            print(f"     DOI: {ref.doi}")

    if len(result.references) > 5:
        print(f"  ... and {len(result.references) - 5} more")

    # Save results if requested
    if args.output:
        output_path = Path(args.output)
        output_format = args.format

        output_text = engine.export_results(result, output_format)

        with open(output_path, 'w') as f:
            f.write(output_text)

        print(f"\nResults saved to: {output_path}")


def cmd_analyze(args):
    """Handle analyze command."""
    print(f"Analyzing paper: {args.paper}")
    print()

    # Initialize search engine
    engine = AcademicSearchEngine(
        nlp_method=args.nlp_method,
        pdf_method=args.pdf_method
    )

    # Analyze the paper
    result = engine.analyze_paper(Path(args.paper), top_n=args.top_n)

    # Display results
    print("\n" + "=" * 60)
    print("PAPER ANALYSIS")
    print("=" * 60)

    print(f"\nPaper: {result['paper_path']}")
    print(f"Pages: {result['num_pages']}")
    print(f"Characters: {result['num_chars']}")

    print(f"\nTOP {len(result['top_terms'])} TERMS:")
    for term, score in result['top_terms']:
        print(f"  - {term} ({score:.3f})")

    print(f"\nREFERENCES: {result['num_references']}")
    for i, ref in enumerate(result['references'][:10], 1):
        title = ref.title or "Unknown title"
        print(f"  {i}. {title}")


def cmd_crawl(args):
    """Handle crawl command."""
    print(f"Starting recursive crawl from: {args.paper}")
    print(f"Key terms: {args.terms}")
    print(f"Max depth: {args.depth}")
    print(f"Max papers per level: {args.max_papers}")
    print()

    # Initialize components
    engine = AcademicSearchEngine(
        nlp_method=args.nlp_method,
        pdf_method=args.pdf_method
    )

    downloader = PaperDownloader(
        download_dir=args.download_dir,
        delay=args.delay
    )

    crawler = RecursiveCrawler(
        search_engine=engine,
        paper_downloader=downloader,
        max_depth=args.depth,
        max_papers_per_level=args.max_papers,
        download_dir=args.download_dir,
        results_dir=args.results_dir
    )

    # Start crawl
    graph = crawler.crawl(
        Path(args.paper),
        args.terms,
        session_name=args.session_name
    )

    # Display summary
    print("\n" + "=" * 60)
    print("CRAWL COMPLETED")
    print("=" * 60)
    print(f"\nTotal papers processed: {len(graph)}")

    # Group by depth
    by_depth = {}
    for node in graph.values():
        if node.depth not in by_depth:
            by_depth[node.depth] = []
        by_depth[node.depth].append(node)

    print("\nPapers by depth:")
    for depth in sorted(by_depth.keys()):
        print(f"  Depth {depth}: {len(by_depth[depth])} papers")

    print(f"\nResults saved to: {args.results_dir}")

    # Get aggregated similar terms
    all_similar = crawler.get_all_similar_terms()

    print("\nMost common similar terms across all papers:")
    for key_term, similar in all_similar.items():
        print(f"\n  Similar to '{key_term}':")
        for term, score in similar[:10]:
            print(f"    - {term} (avg similarity: {score:.3f})")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='RAGsearch - Academic Paper Search Tool with Recursive Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Search a single paper
  ragsearch search paper.pdf "machine learning" "neural networks" -o results.json

  # Analyze a paper
  ragsearch analyze paper.pdf --top-n 50

  # Recursive crawl through references
  ragsearch crawl paper.pdf "deep learning" "transformers" --depth 2 --max-papers 5

For more information, visit: https://github.com/yourusername/ragsearch
        """
    )

    # Global options
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--nlp-method', choices=['tfidf', 'sentence_transformers'],
                       default='tfidf', help='NLP method to use (default: tfidf)')
    parser.add_argument('--pdf-method', choices=['pdfplumber', 'pypdf2'],
                       default='pdfplumber', help='PDF extraction method (default: pdfplumber)')

    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')

    # Search command
    search_parser = subparsers.add_parser('search',
                                          help='Search a paper for key terms')
    search_parser.add_argument('paper', help='Path to PDF paper')
    search_parser.add_argument('terms', nargs='+', help='Key terms to search for')
    search_parser.add_argument('-o', '--output', help='Output file path')
    search_parser.add_argument('-f', '--format', choices=['json', 'markdown', 'text'],
                              default='markdown', help='Output format (default: markdown)')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze',
                                           help='Analyze a paper (exploratory)')
    analyze_parser.add_argument('paper', help='Path to PDF paper')
    analyze_parser.add_argument('--top-n', type=int, default=50,
                               help='Number of top terms to extract (default: 50)')

    # Crawl command
    crawl_parser = subparsers.add_parser('crawl',
                                         help='Recursively crawl through paper references')
    crawl_parser.add_argument('paper', help='Path to initial PDF paper')
    crawl_parser.add_argument('terms', nargs='+', help='Key terms to search for')
    crawl_parser.add_argument('-d', '--depth', type=int, default=2,
                             help='Maximum recursion depth (default: 2)')
    crawl_parser.add_argument('-m', '--max-papers', type=int, default=5,
                             help='Maximum papers to download per level (default: 5)')
    crawl_parser.add_argument('--download-dir', default='data/papers',
                             help='Directory for downloaded papers (default: data/papers)')
    crawl_parser.add_argument('--results-dir', default='data/results',
                             help='Directory for results (default: data/results)')
    crawl_parser.add_argument('--delay', type=float, default=2.0,
                             help='Delay between downloads in seconds (default: 2.0)')
    crawl_parser.add_argument('--session-name', help='Name for this crawl session')

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Setup logging
    setup_logging(args.verbose)

    # Execute command
    try:
        if args.command == 'search':
            cmd_search(args)
        elif args.command == 'analyze':
            cmd_analyze(args)
        elif args.command == 'crawl':
            cmd_crawl(args)
    except Exception as e:
        logging.error(f"Error: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == '__main__':
    main()
