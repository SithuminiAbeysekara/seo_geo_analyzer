# src/queries/synthetic.py

from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import json
import re

class SyntheticQueryGenerator:
    def __init__(self, llm: ChatGroq, coverage_config: Dict):
        self.llm = llm
        self.coverage_config = coverage_config
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a synthetic query generator for e‑commerce search.
Generate EXACTLY {n_queries} unique search queries that match this pattern:

Seed: {seed_query}

Intent: {intent_type}
Instruction: {instruction}

Return ONLY a JSON list of strings, like:
["query1", "query2", "query3", ...]

Do NOT add explanations, markdown, or extra text.
"""),
            ("user", "{seed_query}")
        ])

    def generate_queries(self, seed_query: str) -> List[Dict[str, str]]:
        n_per_intent = self.coverage_config["n_synthetic_per_intent"]
        intent_prompts = self.coverage_config["intent_prompts"]

        all_queries = []
        for intent, instruction in intent_prompts.items():
            chain = self.prompt_template | self.llm | StrOutputParser()
            response = chain.invoke({
                "n_queries": n_per_intent,
                "seed_query": seed_query,
                "intent_type": intent,
                "instruction": instruction
            })

            try:
                json_match = re.search(r"\[[^\]]*\]", response)
                if json_match:
                    cleaned = json_match.group(0)
                    query_texts = json.loads(cleaned)
                else:
                    query_texts = self._parse_as_list(response)
            except:
                query_texts = [response[:100] + "..."]

            for text in query_texts:
                all_queries.append({
                    "text": str(text),
                    "intent_type": intent,
                    "generated_by": "synthetic"
                })
        return all_queries

    def _parse_as_list(self, text: str) -> List[str]:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return [line for line in lines if line and not line.startswith("Json")]
