"""Thin Ollama client (chat + embeddings + vision) that records tokens and latency.

Ollama returns exact token counts from the model's own tokenizer:
  prompt_eval_count -> input tokens, eval_count -> output tokens.
Set MMRAG_MOCK=1 to use a deterministic offline mock (used by tests/CI).
"""
from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import time
from dataclasses import dataclass, field

import requests

from .config import load_config


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    raw: dict = field(default_factory=dict)


def approx_tokens(text: str) -> int:
    """Fallback estimate (~4 chars/token) used only when the server gives no count."""
    return max(1, math.ceil(len(text) / 4))


class OllamaClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        o = self.cfg["ollama"]
        self.host = o["host"].rstrip("/")
        self.timeout = o.get("timeout_s", 180)
        self._embed_cache: dict[tuple[str, str], list[float]] = {}

    # ---------------- chat ----------------
    def chat(self, messages: list[dict], model: str | None = None, temperature: float | None = None,
             max_tokens: int = 512, json_mode: bool = False, images: list[bytes] | None = None,
             think: bool | None = False) -> LLMResult:
        o = self.cfg["ollama"]
        model = model or o["llm"]
        msgs = [dict(m) for m in messages]
        if images:
            msgs[-1]["images"] = [base64.b64encode(b).decode() for b in images]
        payload = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": {
                "temperature": o["temperature"] if temperature is None else temperature,
                "seed": o["seed"],
                "num_ctx": o["num_ctx"],
                "num_predict": max_tokens,
            },
        }
        if think is not None and model.startswith(("qwen3", "deepseek-r1", "gpt-oss")):
            payload["think"] = think
        if json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        dt = time.perf_counter() - t0
        text = data.get("message", {}).get("content", "")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        prompt_txt = "\n".join(m["content"] for m in messages)
        return LLMResult(text, data.get("prompt_eval_count") or approx_tokens(prompt_txt),
                         data.get("eval_count") or approx_tokens(text), dt, model, data)

    # ---------------- embeddings ----------------
    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        todo = [(i, t) for i, t in enumerate(texts) if (model, t) not in self._embed_cache]
        for i, t in enumerate(texts):
            if (model, t) in self._embed_cache:
                out[i] = self._embed_cache[(model, t)]
        for s in range(0, len(todo), 32):
            batch = todo[s:s + 32]
            r = requests.post(f"{self.host}/api/embed",
                              json={"model": model, "input": [t[:6000] for _, t in batch]},
                              timeout=self.timeout)
            r.raise_for_status()
            for (i, t), e in zip(batch, r.json()["embeddings"]):
                self._embed_cache[(model, t)] = e
                out[i] = e
        return out  # type: ignore[return-value]


class MockClient(OllamaClient):
    """Offline stand-in: hashed bag-of-words embeddings and an extractive 'LLM'."""

    DIM = 384

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self._embed_cache = {}

    def embed(self, texts, model):
        vecs = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5((model + w).encode()).hexdigest(), 16)
                v[h % self.DIM] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / n for x in v])
        return vecs

    def chat(self, messages, model=None, temperature=None, max_tokens=512, json_mode=False,
             images=None, think=False):
        prompt = "\n".join(m["content"] for m in messages)
        if json_mode:
            text = '{"correctness": 1.0, "faithful": 1, "answered": 1.0, "reason": "mock", "question": "What is the GNPA ratio?", "answer": "2.8", "diagnosis": "mock", "change": "mock", "instructions": "Cite [S1]. I could not find evidence for this in the document collection."}'
        else:
            # extractive: first context line that shares words with the question + its citation
            q = messages[-1]["content"]
            m = re.search(r"\[(S\d+)\]", prompt)
            text = (f"Based on the context, see source [{m.group(1)}]." if m
                    else "I don't have enough evidence in the documents to answer that.")
        time.sleep(0.01)
        return LLMResult(text, approx_tokens(prompt), approx_tokens(text), 0.01, model or "mock")


def get_client(cfg: dict | None = None) -> OllamaClient:
    return MockClient(cfg) if os.environ.get("MMRAG_MOCK") == "1" else OllamaClient(cfg)
