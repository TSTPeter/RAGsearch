#!/usr/bin/env python3
"""
Basic usage examples for RAGsearch.
"""

from pathlib import Path
from ragsearch import AcademicSearchEngine, RecursiveCrawler, PaperDownloader


def example_1_search_single_paper():
    """Example 1: Search a single paper for key terms."""
    print("=" * 60)
    print("Example 1: Search a single paper")
    print("=" * 60)

    # Initialize search engine
    engine = AcademicSearchEngine()

    # Define your paper and key terms
    paper_path = Path("path/to/your/paper.pdf")
    key_terms = ["machine learning", "neural network", "deep learning"]

    # Search the paper
    result = engine.search_paper(paper_path, key_terms)

    # Access results
    print(f"\nSearched paper: {result.paper_path}")
    print(f"Key terms: {result.key_terms}")

    # Show similar terms
    for key_term, similar in result.similar_terms.items():
        print(f"\nTerms similar to '{key_term}':")
        for term, score in similar[:5]:
            print(f"  - {term} (similarity: {score:.3f})")

    # Export results
    markdown = engine.export_results(result, output_format="markdown")
    with open("results.md", "w") as f:
        f.write(markdown)

    print("\nResults exported to results.md")


def example_2_analyze_paper():
    """Example 2: Analyze a paper without specific key terms."""
    print("\n" + "=" * 60)
    print("Example 2: Analyze a paper (exploratory)")
    print("=" * 60)

    engine = AcademicSearchEngine()
    paper_path = Path("path/to/your/paper.pdf")

    # Analyze the paper
    analysis = engine.analyze_paper(paper_path, top_n=30)

    print(f"\nPaper: {analysis['paper_path']}")
    print(f"Pages: {analysis['num_pages']}")
    print(f"References: {analysis['num_references']}")

    print("\nTop terms:")
    for term, score in analysis['top_terms'][:10]:
        print(f"  - {term} ({score:.3f})")


def example_3_recursive_crawl():
    """Example 3: Recursively crawl through paper references."""
    print("\n" + "=" * 60)
    print("Example 3: Recursive crawl through references")
    print("=" * 60)

    # Initialize components
    engine = AcademicSearchEngine()
    downloader = PaperDownloader(download_dir="data/papers")

    crawler = RecursiveCrawler(
        search_engine=engine,
        paper_downloader=downloader,
        max_depth=2,  # Go 2 levels deep
        max_papers_per_level=3  # Download max 3 papers per level
    )

    # Start crawl
    paper_path = Path("path/to/your/paper.pdf")
    key_terms = ["neural network", "attention mechanism"]

    print(f"\nStarting crawl from: {paper_path}")
    print(f"Key terms: {key_terms}")

    graph = crawler.crawl(paper_path, key_terms, session_name="my_crawl")

    # View results
    print(f"\nProcessed {len(graph)} papers total")

    # Get aggregated similar terms across all papers
    all_similar = crawler.get_all_similar_terms()

    for key_term, similar in all_similar.items():
        print(f"\nMost common terms similar to '{key_term}' (across all papers):")
        for term, avg_score in similar[:10]:
            print(f"  - {term} (avg similarity: {avg_score:.3f})")


def example_4_custom_nlp():
    """Example 4: Use sentence transformers for better similarity."""
    print("\n" + "=" * 60)
    print("Example 4: Advanced NLP with sentence transformers")
    print("=" * 60)

    # Use sentence transformers (requires: pip install sentence-transformers)
    engine = AcademicSearchEngine(
        nlp_method="sentence_transformers",
        pdf_method="pdfplumber"
    )

    paper_path = Path("path/to/your/paper.pdf")
    key_terms = ["transformer architecture", "self-attention"]

    result = engine.search_paper(paper_path, key_terms)

    print("\nUsing sentence transformers for semantic similarity:")
    for key_term, similar in result.similar_terms.items():
        print(f"\nSimilar to '{key_term}':")
        for term, score in similar[:5]:
            print(f"  - {term} (similarity: {score:.3f})")


def example_5_programmatic_usage():
    """Example 5: Full programmatic control."""
    print("\n" + "=" * 60)
    print("Example 5: Full programmatic control")
    print("=" * 60)

    from ragsearch.pdf_parser import PDFParser
    from ragsearch.nlp_analyzer import NLPAnalyzer
    from ragsearch.reference_extractor import ReferenceExtractor

    # Initialize individual components
    pdf_parser = PDFParser(method="pdfplumber")
    nlp_analyzer = NLPAnalyzer(method="tfidf")
    ref_extractor = ReferenceExtractor()

    paper_path = Path("path/to/your/paper.pdf")

    # Extract text
    extracted = pdf_parser.extract_text(paper_path)
    text = extracted['text']

    print(f"\nExtracted {len(text)} characters")

    # Extract top terms
    top_terms = nlp_analyzer.extract_terms(text, top_n=20)
    print("\nTop terms:")
    for term, score in top_terms[:10]:
        print(f"  - {term} ({score:.3f})")

    # Find similar terms
    key_terms = ["artificial intelligence"]
    similar = nlp_analyzer.find_similar_terms(key_terms, text, top_n=10)

    print(f"\nSimilar to '{key_terms[0]}':")
    for term, score in similar[key_terms[0]][:5]:
        print(f"  - {term} ({score:.3f})")

    # Extract references
    references = ref_extractor.extract_references(text, extracted['pages'])
    print(f"\nFound {len(references)} references")


if __name__ == "__main__":
    print("RAGsearch Examples")
    print("Note: Update the paper paths before running!")
    print()

    # Uncomment the examples you want to run:

    # example_1_search_single_paper()
    # example_2_analyze_paper()
    # example_3_recursive_crawl()
    # example_4_custom_nlp()
    # example_5_programmatic_usage()

    print("\nUpdate the paper paths and uncomment examples to run them.")
