"""Prompt variants for the ablation study (Task A5 / E7).

zero_shot   bare question + sources, one-line instruction
fstring     Python f-string with role + rules (citation, refusal, brevity)
three_shot  fstring rules + 3 worked examples (one per modality)
jinja2      Jinja2 template filled from the ONTOLOGY (source metadata placeholders, modality-specific
            rules, router hint) – see answer.j2
react       ReAct: Thought / Action: search[...] / Observation loop (max 2 searches) -> Final Answer
create      CREATE framework (Character, Request, Examples, Adjustments, Type of output, Extras)
optimized   jinja2 template with instructions + demos learned by the self-improving loop (optimize.py)
naive_pages naive token baseline: same rules as fstring but whole PAGES of the top documents as context
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

HERE = Path(__file__).parent
_env = Environment(loader=FileSystemLoader(str(HERE)), undefined=StrictUndefined, trim_blocks=False)

BASE_RULES = ("Rules:\n"
              "1. Use ONLY the sources. Cite every claim with its tag, e.g. [S2].\n"
              "2. Copy numbers, units and periods exactly as written in the source.\n"
              "3. If the sources do not contain the answer, reply exactly: "
              "\"I could not find evidence for this in the document collection.\"\n"
              "4. Answer in at most 3 sentences.")
DEFAULT_INSTRUCTIONS = BASE_RULES

VARIANTS = ["zero_shot", "fstring", "three_shot", "jinja2", "react", "create"]


def fewshots() -> list[dict]:
    return yaml.safe_load((HERE / "fewshot.yaml").read_text(encoding="utf-8"))["examples"]


def optimized_state() -> dict:
    p = HERE / "optimized.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"instructions": DEFAULT_INSTRUCTIONS, "examples": []}


def fmt_sources(sources: list[dict], with_meta: bool = True) -> str:
    out = []
    for s in sources:
        head = f"[{s['tag']}]"
        if with_meta:
            head += f" ({s['doc_id']} p.{s['page']} | {s['modality']})"
        out.append(f"{head}\n{s['text']}")
    return "\n\n".join(out)


def build(variant: str, question: str, sources: list[dict], route: dict | None = None,
          publishers: list[str] | None = None) -> list[dict]:
    route = route or {"modality": None, "topics": []}
    if variant == "zero_shot":
        return [{"role": "user", "content": f"{fmt_sources(sources, False)}\n\nAnswer the question using the text above and cite tags like [S1].\nQuestion: {question}"}]

    if variant in ("fstring", "naive_pages"):
        sys = f"You are a financial-regulation research assistant.\n{BASE_RULES}"
        user = f"Sources:\n{fmt_sources(sources)}\n\nQuestion: {question}\nAnswer:"
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    if variant == "three_shot":
        shots = "\n\n".join(f"Example {i}\nSources:\n{e['context']}\nQuestion: {e['question']}\nAnswer: {e['answer']}"
                            for i, e in enumerate(fewshots(), 1))
        sys = f"You are a financial-regulation research assistant.\n{BASE_RULES}\n\n{shots}"
        user = f"Sources:\n{fmt_sources(sources)}\n\nQuestion: {question}\nAnswer:"
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    if variant in ("jinja2", "optimized"):
        st = optimized_state() if variant == "optimized" else {"instructions": DEFAULT_INSTRUCTIONS, "examples": []}
        sys = _env.get_template("answer.j2").render(
            instructions=st["instructions"], examples=st["examples"], sources=sources, route=route,
            publishers=publishers or ["RBI", "SEBI", "NPCI", "others"],
            has_table=any(s["modality"] == "table" for s in sources),
            has_image=any(s["modality"] == "image" for s in sources))
        return [{"role": "system", "content": sys}, {"role": "user", "content": f"Question: {question}\nAnswer:"}]

    if variant == "create":
        e = fewshots()[1]
        sys = ("C (Character): You are a senior analyst of Indian banking and capital-market regulation.\n"
               "R (Request): Answer the user's question from the numbered sources only.\n"
               f"E (Example): Q: {e['question']} -> A: {e['answer']}\n"
               "A (Adjustments): Cite tags like [S1] after each claim; copy figures exactly; if the sources lack the "
               "answer say \"I could not find evidence for this in the document collection.\"\n"
               "T (Type of output): 1-3 plain sentences, no headings.\n"
               "E (Extras): Tables are markdown; chart text comes from OCR and may be noisy.")
        user = f"Sources:\n{fmt_sources(sources)}\n\nQuestion: {question}\nAnswer:"
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    if variant == "react":
        sys = ("You are a financial-regulation research assistant that reasons step by step.\n"
               "Use this format:\nThought: what you need\nAction: search[<new query>]   (optional, at most 2 times, "
               "only if the sources are not enough)\nObservation: (results will be given to you)\n...\n"
               "Thought: I can answer\nFinal Answer: <1-3 sentences citing tags like [S1]>\n"
               f"{BASE_RULES}")
        user = f"Sources:\n{fmt_sources(sources)}\n\nQuestion: {question}"
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    raise ValueError(f"unknown variant {variant}")
