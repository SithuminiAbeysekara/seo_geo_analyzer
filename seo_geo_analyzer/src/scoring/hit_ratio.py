# src/scoring/hit_ratio.py

import pandas as pd
from typing import List, Tuple
from src.core.models import CoverageRecord

def get_tier_name(similarity: float, thresholds: dict) -> str:
    if similarity >= thresholds["strong"]:      return "STRONG"
    if similarity >= thresholds["weak"]:        return "WEAK"
    if similarity >= thresholds["borderline"]:  return "BORDERLINE"
    return "MISS"

def compute_description_match_hit_ratio(
    coverage_records: List[CoverageRecord],
    thresholds: dict
) -> pd.DataFrame:
    """
    Hit‑ratio per intent: % of queries where at least one product is STRONG.
    """
    df = pd.DataFrame([r.dict() for r in coverage_records])

    stats = []
    for intent in df["query_intent"].unique():
        sub = df[df["query_intent"] == intent]
        total = len(sub)
        strong = (sub["tier"] == "STRONG").sum()
        hit_ratio = strong / total if total > 0 else 0.0
        stats.append({"query_intent": intent, "total_queries": total, "strong_hits": strong, "hit_ratio": hit_ratio})

    return pd.DataFrame(stats)

def save_coverage_outputs(
    coverage_records: List[CoverageRecord],
    hit_stats: pd.DataFrame,
    out_dir: str = "outputs/"
):
    import os
    os.makedirs(out_dir, exist_ok=True)

    # 1. Full report
    df = pd.DataFrame([r.dict() for r in coverage_records])
    df.to_csv(os.path.join(out_dir, "coverage_report.csv"), index=False)

    # 2. Hit‑ratio per intent
    hit_stats.to_csv(os.path.join(out_dir, "coverage_stats.csv"), index=False)

    # 3. Per‑product coverage (for later recommendation)
    per_product = df.groupby("product_id").agg(
        total_queries=("query_text", "count"),
        strong_hits=("tier", lambda x: (x == "STRONG").sum()),
        hit_ratio=("tier", lambda x: (x == "STRONG").sum() / len(x))
    ).reset_index()
    per_product.to_csv(os.path.join(out_dir, "products_with_scores.csv"), index=False)

def compute_intent_audience_hit_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    df: coverage_report with product_category, query_intent, tier
    """
    df["audience"] = df["product_category"].apply(
        lambda x: "sport" if isinstance(x, str) and ("running" in x.lower() or "training" in x.lower()) else "casual"
    )

    result = []
    for (audience, intent), sub in df.groupby(["audience", "query_intent"]):
        total = len(sub)
        strong = (sub["tier"] == "STRONG").sum()
        hit_ratio = float(strong) / total if total > 0 else 0.0
        result.append({
            "audience": audience,
            "query_intent": intent,
            "total_queries": total,
            "strong_hits": int(strong),
            "hit_ratio": hit_ratio
        })

    return pd.DataFrame(result)
