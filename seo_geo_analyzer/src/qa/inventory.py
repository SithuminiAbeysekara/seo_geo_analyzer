# src/qa/inventory.py

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import pandas as pd
from typing import List, Dict
import re
import os
from concurrent.futures import ThreadPoolExecutor, as_completed


INVENTORY_PROMPT = PromptTemplate.from_template(
    'Answer with exactly one word ("yes" or "no").\nQuestion: {question}'
)


def build_inventory_questions(
    products: List[str], in_store_ids: List[str]
) -> List[Dict]:
    """Build yes/no questions about in-store availability."""
    return [
        {
            "product_id": pid,
            "question": f"Is product ID {pid} available in store?",
            "label": "yes" if pid in in_store_ids else "no",
        }
        for pid in products
    ]


def _ask_one(llm: ChatGroq, q: Dict) -> Dict:
    """Single LLM call — used inside thread pool."""
    chain = INVENTORY_PROMPT | llm | StrOutputParser()
    try:
        answer = chain.invoke({"question": q["question"]})
        answer = re.sub(r"[^a-zA-Z]", "", answer).lower()
        correct = int(
            (answer == "yes" and q["label"] == "yes")
            or (answer == "no" and q["label"] == "no")
        )
    except Exception:
        answer, correct = "error", 0

    return {
        "product_id": q["product_id"],
        "question": q["question"],
        "label": q["label"],
        "predicted": answer,
        "is_correct": correct,
    }


def evaluate_inventory_hit_ratio(
    llm: ChatGroq,
    questions: List[Dict],
    out_dir: str = "outputs/",
    max_workers: int = 5,
) -> pd.DataFrame:
    """
    Ask LLM in parallel and compute % of correct yes/no answers.
    max_workers controls parallelism (keep ≤ 5 to avoid Groq rate limits).
    """
    results: List[Dict] = []

    print(
        f"[Inventory QA] Running {len(questions)} checks "
        f"with {max_workers} parallel workers..."
    )
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_ask_one, llm, q): q for q in questions}
        done = 0
        for future in as_completed(futures):
            results.append(future.result())
            done += 1
            if done % 10 == 0 or done == len(questions):
                print(f"  [Inventory QA] {done}/{len(questions)} done...")

    df = pd.DataFrame(results)
    accuracy = df["is_correct"].mean()

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame([{"inventory_hit_ratio": round(accuracy, 4)}]).to_csv(
        os.path.join(out_dir, "inventory_hit_ratio.csv"), index=False
    )
    print(f"[Inventory QA] Hit-ratio: {accuracy:.2%}  → saved inventory_hit_ratio.csv")
    return df
