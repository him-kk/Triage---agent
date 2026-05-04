"""
Setup script for the Multi-Domain Support Triage Agent.
"""

from setuptools import find_packages, setup

setup(
    name="triage-agent",
    version="1.0.0",
    description="Multi-Domain Support Triage Agent for HackerRank, Claude, and Visa",
    author="Triage Agent Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "scikit-learn>=1.3.0",
        "sentence-transformers>=2.2.0",
        "torch>=2.0.0",
        "rich>=13.0.0",
    ],
    extras_require={
        "scraping": ["requests>=2.31.0", "beautifulsoup4>=4.12.0"],
        "async": ["aiohttp>=3.8.0"],
        "eval": ["matplotlib>=3.7.0"],
        "dev": ["pytest>=7.0.0", "black>=23.0.0", "mypy>=1.0.0"],
    },
    entry_points={
        "console_scripts": [
            "triage-agent=triage_agent.cli:main",
        ],
    },
    python_requires=">=3.9",
)
