# src/core/models.py

from pydantic import BaseModel, Field
from typing import List, Optional

class Product(BaseModel):
    id: str
    product_title: str
    product_description: str
    product_bullet_point: str
    product_brand: str
    product_color: str
    product_category: str

    def full_text(self) -> str:
        """Unified text for embedding (title + bullet + description)."""
        return (
            self.product_title + " " +
            self.product_description + " " +
            self.product_bullet_point
        )

class Query(BaseModel):
    text: str
    intent_type: str
    generated_by: str = "synthetic"

class CoverageRecord(BaseModel):
    product_id: str
    product_category: str
    query_text: str
    query_intent: str
    similarity: float
    tier: str
    rank_in_top_k: Optional[int] = None
