# src/pipeline.py

from typing import List
from langchain_groq import ChatGroq
from src.core.models import Product, Query, CoverageRecord
from src.queries.synthetic import SyntheticQueryGenerator
from src.embeddings.encoder import Embedder
from src.retrieval.search import VectorSearchEngine
from src.retrieval.hybrid import HybridSearchEngine
from src.scoring.hit_ratio import (
    compute_description_match_hit_ratio,
    save_coverage_outputs,
    compute_intent_audience_hit_ratio
)
from src.qa.inventory import evaluate_inventory_hit_ratio, build_inventory_questions
import pandas as pd
import numpy as np
import os


def get_tier_name(similarity: float, thresholds: dict) -> str:
    if similarity >= thresholds["strong"]:
        return "STRONG"
    if similarity >= thresholds["weak"]:
        return "WEAK"
    if similarity >= thresholds["borderline"]:
        return "BORDERLINE"
    return "MISS"


def run_pipeline(
    products_csv: str,
    seed: str,
    llm: ChatGroq,
    coverage_cfg: dict,
    out_dir: str = "outputs/",
    batch_size: int = 64,
    max_inventory: int = 20,
    skip_inventory: bool = False,
    max_workers: int = 5,
):
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Load products ────────────────────────────────────────────────────
    print("Loading products...")
    df = pd.read_csv(products_csv)
    products = []
    for _, row in df.iterrows():
        p_data = {
            "id": str(row.get("id", row.get("product_id", _))),
            "product_title": str(row.get("product_title", row.get("title", ""))),
            "product_description": str(
                row.get("product_description", row.get("description", ""))
            ).replace("nan", ""),
            "product_bullet_point": str(
                row.get("product_bullet_point", row.get("bullets", ""))
            ),
            "product_brand": str(row.get("product_brand", row.get("brand", ""))),
            "product_color": str(row.get("product_color", row.get("color", ""))),
            "product_category": str(
                row.get("product_category", row.get("category", ""))
            ),
        }
        products.append(Product(**p_data))

    product_texts = [p.full_text() for p in products]
    print(f"Loaded {len(products)} products.")

    # ── 2. Embed products in batches ────────────────────────────────────────
    print(f"Encoding products in batches of {batch_size}...")
    embedder = Embedder()
    product_embs = _batch_encode(embedder.encode_products, product_texts, batch_size)

    # ── 3. Build indices ────────────────────────────────────────────────────
    searcher = VectorSearchEngine(dim=product_embs.shape[1], distance="cosine")
    searcher.add(product_embs)
    hybrid_engine = HybridSearchEngine(product_texts, searcher)

    # ── 4. Generate synthetic queries ───────────────────────────────────────
    print("Generating synthetic queries...")
    generator = SyntheticQueryGenerator(llm, coverage_cfg)
    raw_queries = generator.generate_queries(seed)
    queries = [Query(**q) for q in raw_queries]
    query_texts = [q.text for q in queries]
    print(f"Generated {len(queries)} synthetic queries.")

    # ── 5. Embed queries in batches ─────────────────────────────────────────
    print(f"Encoding queries in batches of {batch_size}...")
    query_embs = _batch_encode(embedder.encode_queries, query_texts, batch_size)

    # ── 6. Hybrid retrieval & scoring ───────────────────────────────────────
    thresholds = coverage_cfg.get(
        "thresholds", {"strong": 0.7, "weak": 0.5, "borderline": 0.35}
    )
    k_search = min(10, len(products))
    coverage_records: List[CoverageRecord] = []

    print("Running hybrid retrieval and scoring (batched)...")
    for q_start in range(0, len(queries), batch_size):
        q_batch_queries = queries[q_start: q_start + batch_size]
        q_batch_texts = query_texts[q_start: q_start + batch_size]
        q_batch_embs = query_embs[q_start: q_start + batch_size]

        for i, (q, q_text, q_emb) in enumerate(
            zip(q_batch_queries, q_batch_texts, q_batch_embs)
        ):
            sims, idxs = hybrid_engine.search(q_text, q_emb, k=k_search)
            for top_k, (p_idx, sim) in enumerate(zip(idxs, sims)):
                coverage_records.append(
                    CoverageRecord(
                        product_id=products[p_idx].id,
                        product_category=products[p_idx].product_category,
                        query_text=q_text,
                        query_intent=q.intent_type,
                        similarity=float(sim),
                        tier=get_tier_name(float(sim), thresholds),
                        rank_in_top_k=top_k + 1,
                    )
                )

        print(
            f"  Scored {min(q_start + batch_size, len(queries))}/{len(queries)} queries..."
        )

    # ── 7. Save description-match outputs ──────────────────────────────────
    print("Computing hit-ratios and saving outputs...")
    hit_stats = compute_description_match_hit_ratio(coverage_records, thresholds)
    save_coverage_outputs(coverage_records, hit_stats, out_dir)

    cov_df = pd.DataFrame([r.model_dump() for r in coverage_records])
    intent_audience_stats = compute_intent_audience_hit_ratio(cov_df)
    intent_audience_stats.to_csv(
        os.path.join(out_dir, "intent_audience_stats.csv"), index=False
    )
    print("Saved: coverage_report.csv, coverage_stats.csv, intent_audience_stats.csv")

    # ── 8. Inventory QA hit-ratio ───────────────────────────────────────────
    if skip_inventory:
        print("[Inventory QA] Skipped (--skip_inventory flag set).")
    else:
        id_col = (
            "id"
            if "id" in df.columns
            else "product_id"
            if "product_id" in df.columns
            else df.columns[0]
        )
        all_ids = df[id_col].astype(str).tolist()
        # Sample: first half are "in store", limit QA to max_inventory products
        in_store_ids = set(all_ids[:len(all_ids) // 2])
        sampled_ids = all_ids[:max_inventory]
        inventory_questions = build_inventory_questions(sampled_ids, in_store_ids)
        evaluate_inventory_hit_ratio(llm, inventory_questions, out_dir, max_workers=max_workers)
        print("Saved: inventory_hit_ratio.csv")

    print("\n✅ Pipeline complete! Check the outputs/ folder.")


def _batch_encode(encode_fn, texts: List[str], batch_size: int) -> np.ndarray:
    """Encode texts in batches and concatenate results."""
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        results.append(encode_fn(batch))
        print(f"  Encoded {min(i + batch_size, len(texts))}/{len(texts)}...")
    return np.vstack(results)
