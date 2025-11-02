"""
NLP Analyzer module for semantic similarity and term extraction.
"""

import logging
import re
from collections import Counter
from typing import List, Dict, Tuple, Set
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
except ImportError:
    nltk = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logger = logging.getLogger(__name__)


class NLPAnalyzer:
    """Handles NLP tasks including term extraction and semantic similarity."""

    def __init__(self, method: str = "tfidf", model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize NLP analyzer.

        Args:
            method: Method to use ('tfidf', 'sentence_transformers')
            model_name: Name of the sentence transformer model
        """
        self.method = method
        self.model_name = model_name
        self.model = None

        # Initialize components
        self._init_nltk()

        if method == "sentence_transformers":
            self._init_sentence_transformer()

        # Stop words
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            logger.warning("NLTK stopwords not available, using basic set")
            self.stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}

        # Lemmatizer
        try:
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.lemmatizer = None

    def _init_nltk(self):
        """Initialize NLTK resources."""
        if nltk is None:
            logger.warning("NLTK not available. Install it with: pip install nltk")
            return

        # Download required NLTK data
        resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
        for resource in resources:
            try:
                nltk.data.find(f'tokenizers/{resource}')
            except LookupError:
                try:
                    nltk.download(resource, quiet=True)
                except:
                    logger.warning(f"Could not download NLTK resource: {resource}")

    def _init_sentence_transformer(self):
        """Initialize sentence transformer model."""
        if SentenceTransformer is None:
            logger.warning("sentence-transformers not available, falling back to TF-IDF")
            self.method = "tfidf"
            return

        try:
            logger.info(f"Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            logger.error(f"Failed to load sentence transformer: {e}")
            self.method = "tfidf"

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for analysis.

        Args:
            text: Input text

        Returns:
            Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep alphanumeric and spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def extract_terms(self, text: str, top_n: int = 50) -> List[Tuple[str, float]]:
        """
        Extract important terms from text using TF-IDF.

        Args:
            text: Input text
            top_n: Number of top terms to return

        Returns:
            List of (term, score) tuples
        """
        if TfidfVectorizer is None:
            logger.warning("scikit-learn not available, using simple word frequency")
            return self._extract_terms_frequency(text, top_n)

        # Preprocess
        processed = self.preprocess_text(text)

        # Use TF-IDF
        vectorizer = TfidfVectorizer(
            max_features=top_n * 2,
            stop_words=list(self.stop_words),
            ngram_range=(1, 2)  # unigrams and bigrams
        )

        try:
            tfidf_matrix = vectorizer.fit_transform([processed])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]

            # Get top terms
            term_scores = list(zip(feature_names, scores))
            term_scores.sort(key=lambda x: x[1], reverse=True)

            return term_scores[:top_n]
        except:
            return self._extract_terms_frequency(text, top_n)

    def _extract_terms_frequency(self, text: str, top_n: int) -> List[Tuple[str, float]]:
        """Extract terms using simple frequency (fallback method)."""
        processed = self.preprocess_text(text)
        words = processed.split()

        # Filter stop words
        words = [w for w in words if w not in self.stop_words and len(w) > 2]

        # Count frequencies
        word_freq = Counter(words)

        # Normalize scores
        max_freq = max(word_freq.values()) if word_freq else 1
        term_scores = [(term, count / max_freq) for term, count in word_freq.most_common(top_n)]

        return term_scores

    def find_similar_terms(self, key_terms: List[str], text: str, top_n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Find terms similar to the key terms within the text.

        Args:
            key_terms: List of key terms to search for
            text: Text to search in
            top_n: Number of similar terms to find per key term

        Returns:
            Dictionary mapping each key term to list of (similar_term, similarity_score)
        """
        if self.method == "sentence_transformers" and self.model:
            return self._find_similar_terms_transformer(key_terms, text, top_n)
        else:
            return self._find_similar_terms_tfidf(key_terms, text, top_n)

    def _find_similar_terms_tfidf(self, key_terms: List[str], text: str, top_n: int) -> Dict[str, List[Tuple[str, float]]]:
        """Find similar terms using TF-IDF and cosine similarity."""
        if TfidfVectorizer is None or cosine_similarity is None:
            logger.warning("scikit-learn not available, using simple co-occurrence")
            return self._find_similar_terms_cooccurrence(key_terms, text, top_n)

        # Extract all terms from text
        all_terms = self.extract_terms(text, top_n=200)
        all_term_words = [term for term, score in all_terms]

        # Create documents for comparison
        documents = key_terms + all_term_words

        try:
            # Compute TF-IDF vectors
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(documents)

            # Compute similarities
            similarities = cosine_similarity(tfidf_matrix[:len(key_terms)], tfidf_matrix[len(key_terms):])

            # Build results
            results = {}
            for i, key_term in enumerate(key_terms):
                term_sims = [(all_term_words[j], similarities[i][j])
                            for j in range(len(all_term_words))
                            if all_term_words[j].lower() != key_term.lower()]
                term_sims.sort(key=lambda x: x[1], reverse=True)
                results[key_term] = term_sims[:top_n]

            return results
        except:
            return self._find_similar_terms_cooccurrence(key_terms, text, top_n)

    def _find_similar_terms_transformer(self, key_terms: List[str], text: str, top_n: int) -> Dict[str, List[Tuple[str, float]]]:
        """Find similar terms using sentence transformers."""
        # Extract candidate terms from text
        all_terms = self.extract_terms(text, top_n=200)
        all_term_words = [term for term, score in all_terms]

        # Encode key terms and candidate terms
        key_embeddings = self.model.encode(key_terms)
        candidate_embeddings = self.model.encode(all_term_words)

        # Compute similarities
        results = {}
        for i, key_term in enumerate(key_terms):
            similarities = cosine_similarity([key_embeddings[i]], candidate_embeddings)[0]

            term_sims = [(all_term_words[j], float(similarities[j]))
                        for j in range(len(all_term_words))
                        if all_term_words[j].lower() != key_term.lower()]
            term_sims.sort(key=lambda x: x[1], reverse=True)
            results[key_term] = term_sims[:top_n]

        return results

    def _find_similar_terms_cooccurrence(self, key_terms: List[str], text: str, top_n: int) -> Dict[str, List[Tuple[str, float]]]:
        """Find similar terms using simple co-occurrence (fallback method)."""
        processed = self.preprocess_text(text)
        words = processed.split()

        results = {}
        window_size = 10  # Look at words within 10 positions

        for key_term in key_terms:
            cooccurrence = Counter()
            key_term_lower = key_term.lower()

            # Find co-occurring words
            for i, word in enumerate(words):
                if word == key_term_lower:
                    start = max(0, i - window_size)
                    end = min(len(words), i + window_size + 1)

                    for j in range(start, end):
                        if j != i and words[j] not in self.stop_words:
                            cooccurrence[words[j]] += 1

            # Normalize and sort
            max_count = max(cooccurrence.values()) if cooccurrence else 1
            term_scores = [(term, count / max_count)
                          for term, count in cooccurrence.most_common(top_n)]
            results[key_term] = term_scores

        return results

    def search_key_terms(self, key_terms: List[str], text: str) -> Dict[str, List[Dict]]:
        """
        Search for key terms and their contexts in the text.

        Args:
            key_terms: List of terms to search for
            text: Text to search in

        Returns:
            Dictionary mapping terms to list of contexts
        """
        results = {}

        for term in key_terms:
            contexts = []
            pattern = re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE)

            for match in pattern.finditer(text):
                start = max(0, match.start() - 100)
                end = min(len(text), match.end() + 100)
                context = text[start:end].strip()

                contexts.append({
                    'position': match.start(),
                    'context': context,
                    'matched_text': match.group()
                })

            results[term] = contexts

        return results
