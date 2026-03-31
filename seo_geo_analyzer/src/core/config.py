# src/core/config.py

from pathlib import Path
import yaml
from pydantic import BaseModel
from typing import Dict

class Config(BaseModel):
    embedding_model: dict
    indexing: dict
    coverage: dict
    llm: dict

class CoverageConfig(BaseModel):
    intent_prompts: Dict[str, str]
    n_synthetic_per_intent: int
    thresholds: Dict[str, float]

def load_config(yaml_path: str) -> Config:
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return Config(**data)

def load_coverage_config(yaml_path: str) -> CoverageConfig:
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return CoverageConfig(**data)
