# src/retrieval/search.py

import faiss
import numpy as np
from typing import List, Tuple

class VectorSearchEngine:
    def __init__(self, dim: int, distance: str = "cosine"):
        self.distance = distance
        if distance == "cosine":
            self.index = faiss.IndexFlatIP(dim)   # Inner product for cosine
        else:
            self.index = faiss.IndexFlatL2(dim)
        self._normalize = distance == "cosine"

    def add(self, embeddings: np.ndarray):
        if self._normalize:
            embeddings = self.normalize(embeddings)
        embeddings = embeddings.astype("float32")
        self.product_embs = embeddings
        self.index.add(embeddings)

    def normalize(self, embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(1e-10, norms)

    def search(self, query_embeddings: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if self._normalize:
            query_embeddings = self.normalize(query_embeddings)
        query_embeddings = query_embeddings.astype("float32")
        similarity, indices = self.index.search(query_embeddings, k)
        return similarity, indices
