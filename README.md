# RAGsearch

**An iterative academic paper search tool with recursive reference analysis**

RAGsearch is a powerful tool for researchers and academics that allows you to:
- Search academic papers for key terms and find semantically similar concepts
- Extract and analyze references from papers
- Recursively download and analyze cited papers
- Build a comprehensive knowledge graph of related research

## Features

- **PDF Text Extraction**: Extract text from academic papers using multiple backends (pdfplumber, PyPDF2)
- **Semantic Analysis**: Find terms semantically similar to your key terms using TF-IDF or sentence transformers
- **Reference Extraction**: Automatically parse and extract citations from papers
- **Recursive Crawling**: Download and analyze referenced papers automatically
- **Multiple Export Formats**: Export results as JSON, Markdown, or plain text
- **Configurable**: Customize search depth, number of papers, and NLP methods

## Installation

### Basic Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/RAGsearch.git
cd RAGsearch

# Install dependencies
pip install -r requirements.txt

# Install RAGsearch
pip install -e .
```

### Advanced Installation (with Sentence Transformers)

For better semantic similarity analysis:

```bash
pip install -e ".[advanced]"
```

### NLTK Data

The first time you run RAGsearch, it will automatically download required NLTK data. If you want to pre-download:

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## Quick Start

### 1. Search a Single Paper

```bash
ragsearch search paper.pdf "machine learning" "neural networks" -o results.md
```

### 2. Analyze a Paper

```bash
ragsearch analyze paper.pdf --top-n 50
```

### 3. Recursive Crawl

```bash
ragsearch crawl paper.pdf "deep learning" "transformers" --depth 2 --max-papers 5
```

## Usage

### Command Line Interface

RAGsearch provides three main commands:

#### 1. Search Command

Search a paper for specific key terms and find related concepts:

```bash
ragsearch search <paper.pdf> <term1> <term2> ... [options]

Options:
  -o, --output FILE        Save results to file
  -f, --format FORMAT      Output format: json, markdown, text (default: markdown)
  --nlp-method METHOD      NLP method: tfidf, sentence_transformers (default: tfidf)
  --pdf-method METHOD      PDF parser: pdfplumber, pypdf2 (default: pdfplumber)
```

Example:
```bash
ragsearch search paper.pdf "attention mechanism" "transformer" -o results.json -f json
```

#### 2. Analyze Command

Perform exploratory analysis on a paper:

```bash
ragsearch analyze <paper.pdf> [options]

Options:
  --top-n N               Number of top terms to extract (default: 50)
  --nlp-method METHOD     NLP method to use
  --pdf-method METHOD     PDF parser to use
```

Example:
```bash
ragsearch analyze paper.pdf --top-n 30
```

#### 3. Crawl Command

Recursively search through paper references:

```bash
ragsearch crawl <paper.pdf> <term1> <term2> ... [options]

Options:
  -d, --depth N              Maximum recursion depth (default: 2)
  -m, --max-papers N         Max papers per level (default: 5)
  --download-dir DIR         Download directory (default: data/papers)
  --results-dir DIR          Results directory (default: data/results)
  --delay SECONDS           Delay between downloads (default: 2.0)
  --session-name NAME       Name for this crawl session
```

Example:
```bash
ragsearch crawl paper.pdf "neural network" "backpropagation" \
  --depth 3 --max-papers 10 --session-name my_research
```

### Python API

You can also use RAGsearch programmatically:

```python
from pathlib import Path
from ragsearch import AcademicSearchEngine, RecursiveCrawler

# Search a single paper
engine = AcademicSearchEngine()
result = engine.search_paper(
    Path("paper.pdf"),
    ["machine learning", "neural networks"]
)

# Access results
print(f"Found {len(result.references)} references")
for term, similar in result.similar_terms.items():
    print(f"Similar to '{term}':")
    for word, score in similar[:5]:
        print(f"  - {word} ({score:.3f})")

# Recursive crawl
crawler = RecursiveCrawler(
    search_engine=engine,
    max_depth=2,
    max_papers_per_level=5
)

graph = crawler.crawl(
    Path("paper.pdf"),
    ["deep learning"],
    session_name="my_crawl"
)
```

See `examples/basic_usage.py` for more examples.

## Configuration

You can configure RAGsearch using environment variables:

```bash
# NLP method
export RAGSEARCH_NLP_METHOD=tfidf  # or sentence_transformers

# PDF parsing method
export RAGSEARCH_PDF_METHOD=pdfplumber  # or pypdf2

# Search settings
export RAGSEARCH_TOP_TERMS=50
export RAGSEARCH_SIMILAR_TERMS=20

# Crawler settings
export RAGSEARCH_MAX_DEPTH=3
export RAGSEARCH_MAX_PAPERS_PER_LEVEL=5
export RAGSEARCH_DOWNLOAD_DELAY=2.0

# Logging
export RAGSEARCH_LOG_LEVEL=INFO  # DEBUG, INFO, WARNING, ERROR
```

Or edit `config.py` directly.

## How It Works

### 1. PDF Text Extraction

RAGsearch extracts text from PDFs using either:
- **pdfplumber**: Better formatting preservation (recommended)
- **PyPDF2**: Faster but less accurate

### 2. NLP Analysis

Two methods are available:

**TF-IDF (default)**:
- Fast and lightweight
- No additional downloads required
- Good for finding related terms based on co-occurrence

**Sentence Transformers**:
- Better semantic understanding
- Requires additional installation: `pip install sentence-transformers`
- Uses pre-trained models for embeddings

### 3. Reference Extraction

The reference extractor:
- Identifies the reference section in papers
- Parses citations using multiple patterns
- Extracts metadata (authors, year, DOI, title, etc.)

### 4. Paper Download

RAGsearch attempts to download papers from:
- arXiv (open access)
- DOI.org redirects
- Direct PDF links

**Note**: Paper downloading respects rate limits and may not always succeed due to paywalls.

### 5. Recursive Crawling

The crawler:
1. Searches the initial paper for key terms
2. Extracts references from the paper
3. Downloads referenced papers
4. Recursively applies the same process to downloaded papers
5. Aggregates results across all papers

## Output

### Search Results

When searching a paper, you get:
- **Term contexts**: Where key terms appear in the document
- **Similar terms**: Semantically related terms with similarity scores
- **Top terms**: Most important terms in the document
- **References**: Extracted citations with metadata

### Crawl Results

When running a recursive crawl, RAGsearch creates:
- `{session}_graph.json`: Citation graph structure
- `{session}_summary.md`: Summary report with aggregated analysis
- Individual result files for each paper
- Downloaded PDFs in the papers directory

## Examples

### Example 1: Research Literature Review

```bash
# Start with a seminal paper and explore citations
ragsearch crawl "attention_is_all_you_need.pdf" \
  "transformer" "attention" "self-attention" \
  --depth 2 --max-papers 10 \
  --session-name transformer_research
```

### Example 2: Concept Exploration

```bash
# Find papers using similar concepts
ragsearch search paper.pdf "reinforcement learning" "policy gradient" \
  -o concept_analysis.md
```

### Example 3: Reference Analysis

```bash
# Just analyze what papers are cited
ragsearch analyze paper.pdf --top-n 100
```

## Limitations

- **Paper Download**: Not all papers are freely available. You may need institutional access.
- **Reference Parsing**: Accuracy depends on paper formatting. Some references may be missed.
- **Rate Limits**: Respectful delays are built-in, but servers may still block requests.
- **PDF Quality**: OCR PDFs or poorly formatted papers may have extraction issues.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - See LICENSE file for details.

## Citation

If you use RAGsearch in your research, please cite:

```bibtex
@software{ragsearch,
  title = {RAGsearch: An Iterative Academic Paper Search Tool},
  author = {RAGsearch Team},
  year = {2024},
  url = {https://github.com/yourusername/RAGsearch}
}
```

## Acknowledgments

This tool uses:
- [pdfplumber](https://github.com/jsvine/pdfplumber) for PDF extraction
- [NLTK](https://www.nltk.org/) for NLP processing
- [scikit-learn](https://scikit-learn.org/) for TF-IDF
- [sentence-transformers](https://www.sbert.net/) for embeddings (optional)

## Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check the `examples/` directory for usage examples
- Review the documentation in each module
