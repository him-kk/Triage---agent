"""
Embedding-based RAG retrieval system.

Supports:
- Semantic search with sentence-transformers
- Hybrid search (BM25 + semantic)
- Corpus chunking with overlap
- Top-K retrieval with similarity thresholds
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class CorpusChunk:
    """A single chunk of the support corpus."""
    id: str
    text: str
    source: str
    company: str
    metadata: Dict
    embedding: Optional[np.ndarray] = None


class CorpusManager:
    """Manages support corpus ingestion and chunking."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[CorpusChunk] = []
    
    def add_document(self, text: str, source: str, company: str, metadata: Dict = None):
        """Add a document to the corpus, chunking it automatically."""
        if metadata is None:
            metadata = {}
        
        # Clean and normalize
        text = self._clean_text(text)
        
        # Split into chunks
        text_chunks = self._chunk_text(text)
        
        for i, chunk_text in enumerate(text_chunks):
            chunk_id = hashlib.md5(
                f"{source}:{company}:{i}:{chunk_text[:100]}".encode()
            ).hexdigest()[:12]
            
            chunk = CorpusChunk(
                id=chunk_id,
                text=chunk_text,
                source=source,
                company=company,
                metadata=metadata,
            )
            self.chunks.append(chunk)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove special artifacts
        text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", text)
        return text.strip()
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks by sentences.
        
        Tries to break at sentence boundaries for coherence.
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        # Split into sentences (simple heuristic)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            
            if current_length + sentence_len <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_len + 1  # +1 for space
            else:
                # Save current chunk
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and current_chunk:
                    # Take last sentences that fit in overlap
                    overlap_sentences = []
                    overlap_len = 0
                    for s in reversed(current_chunk):
                        if overlap_len + len(s) <= self.chunk_overlap:
                            overlap_sentences.insert(0, s)
                            overlap_len += len(s) + 1
                        else:
                            break
                    current_chunk = overlap_sentences + [sentence]
                    current_length = overlap_len + sentence_len + 1
                else:
                    current_chunk = [sentence]
                    current_length = sentence_len
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks
    
    def get_company_chunks(self, company: Optional[str] = None) -> List[CorpusChunk]:
        """Get chunks filtered by company (case-insensitive)."""
        if company is None:
            return self.chunks
        company_lower = company.lower()
        return [c for c in self.chunks if c.company.lower() == company_lower]
    
    def get_stats(self) -> Dict:
        """Get corpus statistics."""
        companies = {}
        for chunk in self.chunks:
            companies[chunk.company] = companies.get(chunk.company, 0) + 1
        
        return {
            "total_chunks": len(self.chunks),
            "by_company": companies,
            "avg_chunk_size": np.mean([len(c.text) for c in self.chunks]) if self.chunks else 0,
        }


class EmbeddingRetriever:
    """Semantic search retriever using embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            print(f"Loaded embedding model: {self.model_name}")
        except ImportError:
            print("WARNING: sentence-transformers not available, using TF-IDF fallback")
            self.model = None
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts.
        
        Args:
            texts: List of text strings.
            
        Returns:
            numpy array of embeddings.
        """
        if self.model is not None:
            return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        else:
            # Fallback: use TF-IDF
            return self._tfidf_embed(texts)
    
    def _tfidf_embed(self, texts: List[str]) -> np.ndarray:
        """TF-IDF fallback embedding."""
        if not hasattr(self, '_tfidf'):
            self._tfidf = TfidfVectorizer(max_features=384)
            self._tfidf.fit(texts)
        return self._tfidf.transform(texts).toarray()


class HybridRetriever:
    """Hybrid retriever combining semantic and keyword search."""
    
    def __init__(
        self,
        corpus_manager: CorpusManager,
        embedding_retriever: EmbeddingRetriever,
        top_k: int = 5,
        similarity_threshold: float = 0.65,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        self.corpus = corpus_manager
        self.embedder = embedding_retriever
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        
        # Cache for embeddings
        self._chunk_embeddings: Optional[np.ndarray] = None
        self._chunk_index: List[CorpusChunk] = []
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
    
    def build_index(self, company: Optional[str] = None):
        """Build the search index for a company (or all companies).
        
        Args:
            company: Filter to specific company, or None for all.
        """
        chunks = self.corpus.get_company_chunks(company)
        if not chunks:
            print(f"WARNING: No chunks found for company={company}")
            return
        
        self._chunk_index = chunks
        
        # Build semantic embeddings
        texts = [c.text for c in chunks]
        print(f"Building semantic index for {len(chunks)} chunks...")
        self._chunk_embeddings = self.embedder.embed(texts)
        
        # Build BM25 keyword index
        print("Building keyword index...")
        self._tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
        
        print(f"Index built: {len(chunks)} chunks")
    
    def search(self, query: str, company: Optional[str] = None) -> List[Tuple[CorpusChunk, float]]:
        """Search for relevant chunks.
        
        Args:
            query: Search query (ticket text).
            company: Filter by company.
            
        Returns:
            List of (chunk, score) tuples, sorted by score.
        """
        # Build index if needed
        company_lower = company.lower() if company else None
        if not self._chunk_index or (company and not any(c.company.lower() == company_lower for c in self._chunk_index)):
            self.build_index(company)
        
        if not self._chunk_index:
            return []
        
        # Semantic search scores
        query_embedding = self.embedder.embed([query])
        semantic_scores = self._compute_cosine_similarity(
            query_embedding, self._chunk_embeddings
        )
        
        # Keyword search scores
        keyword_scores = self._compute_keyword_scores(query)
        
        # Combine scores
        combined_scores = (
            self.semantic_weight * semantic_scores +
            self.keyword_weight * keyword_scores
        )
        
        # Get top-k
        top_indices = np.argsort(combined_scores)[::-1][:self.top_k]
        
        results = []
        for idx in top_indices:
            score = float(combined_scores[idx])
            if score >= self.similarity_threshold:
                results.append((self._chunk_index[idx], score))
        
        # If no results above threshold, return top 3 anyway (with lower scores)
        if not results and len(top_indices) > 0:
            for idx in top_indices[:3]:
                score = float(combined_scores[idx])
                if score > 0:
                    results.append((self._chunk_index[idx], score))
        
        return results
    
    def _compute_cosine_similarity(
        self, query_emb: np.ndarray, chunk_emb: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarity between query and all chunks."""
        # Normalize
        query_norm = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-8)
        chunk_norm = chunk_emb / (np.linalg.norm(chunk_emb, axis=1, keepdims=True) + 1e-8)
        
        # Cosine similarity
        similarities = np.dot(chunk_norm, query_norm.T).flatten()
        return similarities
    
    def _compute_keyword_scores(self, query: str) -> np.ndarray:
        """Compute BM25-like keyword scores."""
        if self._tfidf_vectorizer is None:
            return np.zeros(len(self._chunk_index))
        
        query_vec = self._tfidf_vectorizer.transform([query])
        
        # Cosine similarity on TF-IDF vectors
        from sklearn.metrics.pairwise import cosine_similarity
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        
        return scores


def load_support_corpus(corpus_dir: str) -> CorpusManager:
    """Load support corpus from directory.
    
    Expects directory structure:
        corpus/
          hackerrank/
            doc1.txt
            doc2.txt
          claude/
            doc1.txt
          visa/
            doc1.txt
    
    Args:
        corpus_dir: Path to corpus directory.
        
    Returns:
        Configured CorpusManager.
    """
    import os
    from pathlib import Path
    
    manager = CorpusManager()
    corpus_path = Path(corpus_dir)
    
    if not corpus_path.exists():
        print(f"WARNING: Corpus directory not found: {corpus_dir}")
        return manager
    
    # Company name mapping from directory names
    COMPANY_NAME_MAP = {
        "hackerrank": "HackerRank",
        "claude": "Claude",
        "visa": "Visa",
    }
    
    for company_dir in corpus_path.iterdir():
        if company_dir.is_dir():
            dir_name = company_dir.name.lower()
            company = COMPANY_NAME_MAP.get(dir_name, company_dir.name.capitalize())
            for doc_file in company_dir.glob("*.txt"):
                with open(doc_file, "r", encoding="utf-8") as f:
                    text = f.read()
                manager.add_document(
                    text=text,
                    source=str(doc_file.name),
                    company=company,
                    metadata={"file": str(doc_file)},
                )
    
    stats = manager.get_stats()
    print(f"Loaded corpus: {stats}")
    
    return manager
