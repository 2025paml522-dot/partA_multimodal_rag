"""Metadata ontology: tag documents/chunks at ingestion and route queries at retrieval time."""
from __future__ import annotations

import re
from functools import lru_cache

import yaml

from .config import load_config


@lru_cache(maxsize=2)
def load_ontology(path: str | None = None) -> dict:
    path = path or load_config()["paths"]["ontology"]
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _first_match(text: str, rules: dict[str, list[str]], default: str) -> str:
    t = f" {text.lower()} "
    for label, kws in rules.items():
        if any(k in t for k in kws):
            return label
    return default


def topics_for(text: str, onto: dict, max_topics: int = 3) -> list[str]:
    t = text.lower()
    scores = {}
    for topic, kws in onto["topic_lexicon"].items():
        n = sum(len(re.findall(r"\b" + re.escape(k) + r"\b", t)) for k in kws)
        if n:
            scores[topic] = n
    return [k for k, _ in sorted(scores.items(), key=lambda x: -x[1])[:max_topics]]


def doc_metadata(file_name: str, title: str, first_text: str, onto: dict | None = None) -> dict:
    onto = onto or load_ontology()
    probe = f"{file_name} {title} {first_text[:3000]}"
    years = re.findall(r"\b(20[0-3]\d)\b", f"{file_name} {title} {first_text[:1500]}")
    return {
        "doc_type": _first_match(f"{file_name} {title} {first_text[:600]}", onto["doc_type_rules"], "other"),
        "publisher": _first_match(probe, onto["publisher_rules"], "other"),
        "year": int(max(years)) if years else 0,
        "doc_topics": topics_for(probe, onto, 4),
        "sensitivity": "public",
    }


def route_query(query: str, onto: dict | None = None) -> dict:
    """Map a question to soft filters/boosts: topics, preferred modality, publisher, year."""
    onto = onto or load_ontology()
    q = query.lower()
    route = {"topics": topics_for(q, onto, 2), "modality": None, "publisher": None, "year": None}
    for mod, cues in onto["modality_cues"].items():
        if any(re.search(r"\b" + re.escape(c) + r"\b", q) for c in cues):
            route["modality"] = mod
            break
    pub = _first_match(q, onto["publisher_rules"], "")
    route["publisher"] = pub or None
    y = re.findall(r"\b(20[0-3]\d)\b", q)
    route["year"] = int(y[0]) if y else None
    return route
