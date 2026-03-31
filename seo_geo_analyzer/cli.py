# cli.py

import os
import argparse
import warnings
from dotenv import load_dotenv
from langchain_groq import ChatGroq

warnings.filterwarnings("ignore", category=FutureWarning)

from src.core.config import load_config, load_coverage_config
from src.pipeline import run_pipeline
from src.recommendations.seo_geo_simple import improve_descriptions_low_hit_ratio

def main():
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--products", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--out_dir", default="outputs/")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for embedding")
    parser.add_argument("--max_inventory", type=int, default=20, help="Max products to run inventory QA on (default 20)")
    parser.add_argument("--skip_inventory", action="store_true", help="Skip inventory QA entirely for max speed")
    parser.add_argument("--max_workers", type=int, default=5, help="Parallel threads for inventory QA (default 5)")
    args = parser.parse_args()

    models_cfg = load_config("config/models.yaml")
    coverage_cfg = load_coverage_config("config/coverage.yaml")

    llm = ChatGroq(
        model_name=models_cfg.llm["model"],
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=models_cfg.llm["temperature"],
        max_tokens=models_cfg.llm["max_tokens"],
    )

    run_pipeline(
        products_csv=args.products,
        seed=args.seed,
        llm=llm,
        coverage_cfg=coverage_cfg.model_dump(),
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        max_inventory=args.max_inventory,
        skip_inventory=args.skip_inventory,
        max_workers=args.max_workers,
    )

    print("\n--- Running Description Auto-Optimization ---")
    improve_descriptions_low_hit_ratio(llm, args.products, os.path.join(args.out_dir, "coverage_report.csv"), args.out_dir)

if __name__ == "__main__":
    main()
