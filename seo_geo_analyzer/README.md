# 🚀 SEO/GEO Ecommerce Optimizer

**An enterprise-grade analytical pipeline designed to bridge the gap between traditional Search Engine Optimization (SEO) and modern Generative Engine Optimization (GEO).**

---

## 📖 Overview

In the era of AI-driven search (Perplexity, ChatGPT, Gemini), simply ranking for keywords isn't enough. Your product data needs to be "answerable" by LLMs. This project provides a comprehensive toolkit to:
1.  **Simulate Real-World Search Traffic**: Harnessing LLMs to generate high-intent customer queries.
2.  **Benchmark Product Visibility**: Utilizing a hybrid search engine to measure how well your products match customer intent.
3.  **Automated Content Optimization**: Automatically rewriting underperforming descriptions to capture missing search footprints.

---

## 🏗️ System Architecture

**Raw Products CSV**
........ [ Ingestion ] ........> **Master Text Blobs**
                                  |
                                  v
**User Seed Phrase**
........ [ GenAI Query ] ......> **70+ Synthetic Customer Queries**
                                  |
                                  v
**Hybrid Retrieval**
........ [ FAISS + TF-IDF ] ...> **Multi-Dimensional Similarity Scoring**
                                  |
                                  v
**Analytics Pipeline**
........ [ Hit Ratio ] ........> **Product Report Cards (Strong/Weak/Miss)**
                                  |
                                  v
**AI Performance Fixer**
........ [ Groq Optimizer ] ...> **Optimized Description CSV (Automated SEO/GEO)**

---

## ✨ Key Features

-   **🧠 Hybrid Search Engine**: Combines **TF-IDF** (lexical precision) and **FAISS** (semantic intent) for a dual-pass evaluation that mimics modern e-commerce search algorithms.
-   **🤖 Synthetic Query Engine**: Uses **Groq Cloud LLM** and **LangChain** to "hallucinate" over 70+ varied customer intents (Informational vs. Transactional).
-   **📈 Granular Hit Ratios**: Maps raw mathematical similarities into human-readable tiers: `STRONG`, `WEAK`, `BORDERLINE`, and `MISS`.
-   **⚡ Automated SEO Agent**: Automatically identifies products with low hit ratios and tasks an LLM with rewriting descriptions to absorb missing keyword traffic.
-   **🧪 Inventory QA Benchmark**: A built-in multi-threaded tester to measure baseline AI hallucination frequency in inventory checks.

---

## 🛠️ Tech Stack

| Component | Technology | Use Case |
| :--- | :--- | :--- |
| **Orchestration** | Python 3.10+, LangChain | Core logic and LLM workflows. |
| **Inference** | Groq (Llama 3 / Mixtral) | Ultra-fast synthetic text generation. |
| **Embeddings** | Sentence-Transformers | 384-dimensional dense vector creation. |
| **Search (Dense)** | FAISS (Facebook AI) | High-speed semantic similarity matching. |
| **Search (Sparse)** | Scikit-Learn (TF-IDF) | Exact keyword matching matrices. |
| **Data Processing** | Pandas, NumPy | Mathematical transformations and analytics. |

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Setup
Create a `.env` file in the root directory and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_key_here
```

### 3. Basic Usage
Run the full analysis pipeline using the CLI:
```bash
python cli.py --products data/raw/products.csv --seed "running shoes, vegan cross trainers"
```

**Advanced Parameters:**
-   `--batch_size`: Control embedding speed (default: 64).
-   `--max_inventory`: Limit products for the speed-test (default: 20).
-   `--skip_inventory`: Skip the hallucination check entirely for max speed.
-   `--max_workers`: Parallel threads for speed (default: 5).

---

## 📊 Outputs Explained

All results are exported to the `outputs/` directory:

-   📄 **`coverage_report.csv`**: A line-by-line log of every query-product match with raw floats and tiers.
-   📄 **`products_with_scores.csv`**: The "Report Card" for your inventory, showing global hit ratio percentages.
-   📄 **`coverage_stats.csv`**: High-level aggregate stats across different intent categories.
-   📄 **`recommended_descriptions.csv`**: The output of the SEO Agent—fully optimized, drop-in replacements for your weakest products.
-   📄 **`inventory_hit_ratio.csv`**: A metric exposing the frequency of AI hallucinations in inventory verification.

---

## 📁 Project Structure

-   `src/`: Core logic (embeddings, search, retrieval, scoring).
-   `config/`: YAML files defining LLM types and hit-ratio thresholds.
-   `data/raw/`: Place your source `products.csv` here.
-   `outputs/`: The generated analytics and optimizations.

---

*Built with ❤️ for AI-First Ecommerce.*
