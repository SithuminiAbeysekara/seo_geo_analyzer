# src/recommendations/seo_geo_simple.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from typing import List, Dict
import pandas as pd
import os


# ─── Prompt: Produce factual, structured, LLM-answerable descriptions ─────────
PROMPT_TEMPLATE = """\
You are an e-commerce content writer specialised in writing product descriptions that:
1. Allow an AI (LLM) to directly answer customer questions just by reading the description.
2. Are rich in factual signals for semantic search.
3. Are natural and human-readable.

---
Product ID  : {product_id}
Product Name: {title}

Current description (may be weak or vague):
{current_description}

Queries this product currently FAILS to match (your writing must fix these):
{weak_queries}

---
Write a NEW description that MUST:
- Sentence 1: Clearly state what the product is (its name, type, and key feature) DO NOT include the phrase "What is this product?".
- Sentence 2: Explain who the product is for and its primary use case (e.g., gym, running, daily wear).
- Sentence 3: State availability facts ("Available in-store and online." OR "Available online only.") and key attributes (color, material, brand if known, size range if relevant).
- Naturally embed words from the failed queries above so a semantic search would match them.
- Be 3 short, complete sentences ONLY. No bullet points. No headers. No conversational filler or introductory phrases.

Return ONLY the new description text. Nothing else.
"""


def build_recommendation_prompt(
    product_id: str,
    title: str,
    current_description: str,
    weak_queries: List[str],
) -> str:
    query_str = "\n".join(f"- {q}" for q in weak_queries[:10])
    return PROMPT_TEMPLATE.format(
        product_id=product_id,
        title=title,
        current_description=current_description,
        weak_queries=query_str,
    )


class DescriptionOptimizer:
    def __init__(self, llm: ChatGroq):
        self.llm = llm
        self.parser = StrOutputParser()
        self.prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    def generate_optimized_description(
        self,
        product_id: str,
        title: str,
        current_description: str,
        weak_queries: List[str],
    ) -> Dict:
        chain = self.prompt | self.llm | self.parser

        query_str = "\n".join(f"- {q}" for q in weak_queries[:10])

        try:
            new_desc = chain.invoke({
                "product_id": product_id,
                "title": title,
                "current_description": current_description,
                "weak_queries": query_str
            }).strip()
        except Exception as e:
            new_desc = f"Optimized description not available. Error: {e}"

        return {
            "product_id": product_id,
            "title": title,
            "current_description": current_description,
            "recommended_description": new_desc,
            "weak_queries_fixed": weak_queries[:10],
        }


def improve_descriptions_low_hit_ratio(
    llm: ChatGroq,
    products_csv: str,
    coverage_csv: str,
    out_dir: str = "outputs/",
    hit_ratio_threshold: float = 0.6,
) -> None:
    """
    Find products with hit_ratio < threshold, collect their missed queries,
    and ask Groq to rewrite their descriptions to be factual & LLM-answerable.
    Saves outputs/recommended_descriptions.json and .csv avoiding any dataset modification.
    """
    df = pd.read_csv(products_csv)

    # Determine the ID column name
    id_col = (
        "id"
        if "id" in df.columns
        else "product_id"
        if "product_id" in df.columns
        else df.columns[0]
    )

    scores_path = os.path.join(out_dir, "products_with_scores.csv")
    if not os.path.exists(scores_path):
        print("[DescriptionOptimizer] products_with_scores.csv not found – skipping.")
        return

    if not os.path.exists(coverage_csv):
        print(f"[DescriptionOptimizer] {coverage_csv} not found – skipping.")
        return

    df_scores = pd.read_csv(scores_path)
    cov_df = pd.read_csv(coverage_csv)
    opt = DescriptionOptimizer(llm)

    low_hit = df_scores[df_scores["hit_ratio"] < hit_ratio_threshold]
    print(
        f"[DescriptionOptimizer] {len(low_hit)} products below "
        f"hit_ratio threshold ({hit_ratio_threshold}). Generating recommendations into separate output files..."
    )

    recommendations = []
    for _, row in low_hit.iterrows():
        prod_id = str(row["product_id"])

        matched = df[df[id_col].astype(str) == prod_id]
        if matched.empty:
            continue
        product_row = matched.iloc[0]

        # Collect all MISS + BORDERLINE queries for this product
        weak = cov_df[
            (cov_df["product_id"].astype(str) == prod_id)
            & (cov_df["tier"].isin(["MISS", "BORDERLINE"]))
        ]["query_text"].drop_duplicates().tolist()

        if not weak:
            continue

        title = str(
            product_row.get("product_title", product_row.get("title", "Unknown"))
        )
        desc = str(
            product_row.get(
                "product_description", product_row.get("description", "")
            )
        ).replace("nan", "")

        result = opt.generate_optimized_description(
            product_id=prod_id,
            title=title,
            current_description=desc,
            weak_queries=weak,
        )
        recommendations.append(result)
        print(f"  ✅ Optimised: {prod_id} – {title[:50]}")

    out_path_json = os.path.join(out_dir, "recommended_descriptions.json")
    out_path_csv = os.path.join(out_dir, "recommended_descriptions.csv")
    os.makedirs(out_dir, exist_ok=True)

    if recommendations:
        df_recs = pd.DataFrame(recommendations)
        df_recs.to_json(
            out_path_json, orient="records", indent=2, force_ascii=False
        )
        df_recs.to_csv(
            out_path_csv, index=False
        )
        print(
            f"[DescriptionOptimizer] Saved {len(recommendations)} "
            f"recommendations WITHOUT modifying the original dataset."
        )
        print(f"  -> JSON: {out_path_json}")
        print(f"  -> CSV : {out_path_csv}")
    else:
        print(
            "[DescriptionOptimizer] No recommendations needed "
            "(all hit-ratios above threshold)."
        )
