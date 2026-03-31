# src/retrieval/hybrid.py

import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
from src.retrieval.search import VectorSearchEngine

class HybridSearchEngine:
    def __init__(self, products: List[str], vector_index: VectorSearchEngine):
        self.products = products
        self.vector_index = vector_index

        # 1. TF-IDF on product text
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform(products)

    def keyword_rank(self, query_text: str, k: int = 10) -> np.ndarray:
        query_vec = self.tfidf.transform([query_text])
        scores = sk_cosine(query_vec, self.tfidf_matrix).flatten()
        # Get top-k product indices by keyword score
        k = min(k, len(scores))
        return np.argsort(scores)[::-1][:k]

    def search(self, query_text: str, query_emb: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        # 1. Keyword-based top-k
        keyword_topk = self.keyword_rank(query_text, k=k)

        # 2. Use those indices as candidates for FAISS
        # Reshape: only compare with those candidates
        candidate_embeddings = np.array([self.vector_index.product_embs[i] for i in keyword_topk])

        # 3. Cosine similarity between query_emb and candidates
        scores = candidate_embeddings @ query_emb.reshape(-1, 1)
        scores = scores.flatten()

        # 4. Final top-k by hybrid score
        indices = np.array(keyword_topk)[np.argsort(scores)[::-1][:k]]
        similarity = np.array([scores[i] for i in range(len(indices))])

        return similarity, indices
