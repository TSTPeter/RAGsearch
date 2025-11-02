#!/usr/bin/env python3
"""
Quick test to verify RAGsearch installation.
"""

import sys
from pathlib import Path

print("Testing RAGsearch installation...")
print("=" * 60)

# Test imports
print("\n1. Testing imports...")
try:
    from ragsearch import (
        AcademicSearchEngine,
        PDFParser,
        NLPAnalyzer,
        ReferenceExtractor,
        PaperDownloader,
        RecursiveCrawler
    )
    print("   ✓ All modules imported successfully")
except ImportError as e:
    print(f"   ✗ Import failed: {e}")
    sys.exit(1)

# Test component initialization
print("\n2. Testing component initialization...")
try:
    pdf_parser = PDFParser(method="pypdf2")  # Use pypdf2 as fallback
    nlp_analyzer = NLPAnalyzer(method="tfidf")
    ref_extractor = ReferenceExtractor()
    search_engine = AcademicSearchEngine(nlp_method="tfidf", pdf_method="pypdf2")
    print("   ✓ All components initialized successfully")
except Exception as e:
    print(f"   ✗ Initialization failed: {e}")
    sys.exit(1)

# Test NLP analyzer
print("\n3. Testing NLP analyzer...")
try:
    sample_text = """
    Machine learning is a field of artificial intelligence. Deep learning
    is a subset of machine learning that uses neural networks. Natural
    language processing is another important area of AI research.
    """

    # Extract top terms
    top_terms = nlp_analyzer.extract_terms(sample_text, top_n=10)
    print(f"   ✓ Extracted {len(top_terms)} terms")

    # Find similar terms
    similar = nlp_analyzer.find_similar_terms(["machine learning"], sample_text, top_n=5)
    print(f"   ✓ Found similar terms for {len(similar)} key terms")

    # Search key terms
    results = nlp_analyzer.search_key_terms(["learning", "neural"], sample_text)
    print(f"   ✓ Searched {len(results)} key terms")
except Exception as e:
    print(f"   ✗ NLP analyzer test failed: {e}")
    import traceback
    traceback.print_exc()

# Test reference extractor
print("\n4. Testing reference extractor...")
try:
    sample_refs = """
    References

    [1] Smith, J. (2020). Machine Learning Fundamentals. Journal of AI, 10(2), 123-145.
    [2] Jones, A. and Brown, B. (2021). "Deep Learning Applications". Proc. of NeurIPS.
    [3] Williams, C. (2019). Neural Networks Today. https://arxiv.org/abs/1234.5678
    """

    references = ref_extractor.extract_references(sample_refs)
    print(f"   ✓ Extracted {len(references)} references")

    if references:
        print(f"   ✓ Sample reference: {references[0].raw_text[:50]}...")
except Exception as e:
    print(f"   ✗ Reference extractor test failed: {e}")
    import traceback
    traceback.print_exc()

# Test configuration
print("\n5. Testing configuration...")
try:
    from config import Config
    Config.create_directories()
    print(f"   ✓ Configuration loaded")
    print(f"   ✓ Data directory: {Config.DATA_DIR}")
except Exception as e:
    print(f"   ✗ Configuration test failed: {e}")

# Summary
print("\n" + "=" * 60)
print("RAGsearch installation test completed!")
print("=" * 60)
print("\nNext steps:")
print("1. Install dependencies: pip install -r requirements.txt")
print("2. Install RAGsearch: pip install -e .")
print("3. Try the examples in examples/basic_usage.py")
print("4. Run: ragsearch --help")
print("\nFor testing with actual PDFs:")
print("- Download a sample paper PDF")
print("- Run: ragsearch analyze <paper.pdf>")
print("\nNote: Some features require NLTK data downloads on first use.")
