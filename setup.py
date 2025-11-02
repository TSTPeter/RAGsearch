"""Setup script for RAGsearch."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

setup(
    name="ragsearch",
    version="0.1.0",
    author="RAGsearch Team",
    description="An iterative search tool for academic papers with key-term analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ragsearch",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "requests>=2.31.0",
        "numpy>=1.24.0",
        "PyPDF2>=3.0.0",
        "pdfplumber>=0.10.0",
        "nltk>=3.8.0",
        "scikit-learn>=1.3.0",
    ],
    extras_require={
        "advanced": [
            "sentence-transformers>=2.2.0",
            "torch>=2.0.0",
        ],
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ragsearch=ragsearch.main:main",
        ],
    },
)
