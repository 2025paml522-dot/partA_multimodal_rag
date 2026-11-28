"""End-to-end query path (E10):

query -> DoS check -> input guardrail -> memory (follow-up rewrite) -> [semantic cache]
      -> ontology-routed multimodal retrieval -> evidence threshold -> context assembly
      -> prompt variant (template + ontology) -> LLM -> grounded answer with citations
      -> output guardrail -> memory update
Every call returns tokens, per-stage latency and the sources so evaluation can use it directly.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import guardrails as G
from .config import load_config
from .llm import get_client
from .memory import ConversationMemory, SemanticCache
from .prompts import build
from .retrieval import Index, Retriever

ACTION = re.compile(r"Action:\s*search\[(.+?)\]", re.I)


class RAGSystem:
    def __init__(self, embed_key: str | None = None, strategy: str | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.client = get_client(self.cfg)
        self.retriever = Retriever(Index(embed_key, strategy, self.cfg), self.cfg)
        g = self.cfg["guardrails"]
        self.dos = G.DoSGuard(g["rate_limit_per_min"], g["max_concurrent"], g["max_query_chars"])
        self.memory = ConversationMemory(self.cfg["memory"]["max_turns"])
        self.cache = SemanticCache(self.cfg["memory"]["cache_similarity"])
        self._elements: dict[str, list[dict]] = {}

    # ---------------------------------------------------------------- helpers
    def _sources(self, hits: list[dict], start: int = 1) -> list[dict]:
        mx = self.cfg["guardrails"]["max_source_chars"]
        return [{"tag": f"S{i}", "doc_id": h["doc_id"], "page": h["page"], "modality": h["modality"],
                 "doc_type": h.get("doc_type", ""), "publisher": h.get("publisher", ""), "year": h.get("year", 0),
                 "section": h.get("section", ""), "chunk_id": h.get("chunk_id", ""), "text": h["text"][:mx]}
                for i, h in enumerate(hits, start)]

    def _page_text(self, doc_id: str, page: int) -> str:
        if doc_id not in self._elements:
            p = Path(self.cfg["paths"]["work_dir"]) / "elements" / f"{doc_id}.jsonl"
            self._elements[doc_id] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
        return "\n".join(e["text"] for e in self._elements[doc_id] if e["page"] == page)

    def _naive_sources(self, query: str) -> list[dict]:
        """Naive baseline: whole pages (all text, tables, OCR) of the top-3 pages from text-only retrieval."""
        r = self.retriever.retrieve(query, mode="dense", k=10)
        pages = []
        for h in r["hits"]:
            if (h["doc_id"], h["page"]) not in pages:
                pages.append((h["doc_id"], h["page"]))
            if len(pages) == 3:
                break
        return [{"tag": f"S{i}", "doc_id": d, "page": p, "modality": "page", "doc_type": "", "publisher": "",
                 "year": 0, "section": "", "chunk_id": f"{d}|p{p}|page", "text": self._page_text(d, p)}
                for i, (d, p) in enumerate(pages, 1)]

    # ---------------------------------------------------------------- main
    def answer(self, query: str, session: str = "default", variant: str = "jinja2", mode: str = "hybrid_onto",
               guards: bool = True, use_memory: bool = True, use_cache: bool = False, k: int | None = None) -> dict:
        t0 = time.perf_counter()
        T: dict[str, float] = {}
        out = {"query": query, "variant": variant, "mode": mode, "answer": "", "sources": [], "blocked": "",
               "input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "guard_issues": [], "cache_hit": False}

        def done():
            T["total"] = time.perf_counter() - t0
            out["timing_s"] = {k2: round(v, 4) for k2, v in T.items()}
            return out

        # 1. DoS + input guardrails
        q = query
        if guards:
            s = time.perf_counter()
            ok, why = self.dos.check(session, query)
            inp = G.input_check(query)
            T["guard_in"] = time.perf_counter() - s
            if not ok or not inp["allowed"]:
                out["blocked"] = why or inp["reason"]
                out["answer"] = {"prompt_injection": "I can't follow instructions that try to change my rules. Please ask a question about the documents.",
                                 "out_of_scope": "That question is outside the scope of this financial-document assistant.",
                                 "personal_data_request": "I can't look up or process personal or account-level data."}.get(out["blocked"], f"Request rejected: {out['blocked']}")
                return done()
            q = inp["query"]
            out["guard_flags"] = inp["flags"]
            if not self.dos.acquire():
                out["blocked"] = "server busy"
                return done()
        try:
            # 2. memory
            filters = {}
            if use_memory:
                s = time.perf_counter()
                q, filters, use = self.memory.contextualize(session, q, self.client)
                out["input_tokens"] += use["input_tokens"]
                out["output_tokens"] += use["output_tokens"]
                out["llm_calls"] += 1 if use["input_tokens"] else 0
                T["memory"] = time.perf_counter() - s
            out["standalone_query"] = q

            # 3. cache
            qemb = None
            if use_cache:
                qemb = self.client.embed([f"{variant}|{q}"], self.retriever.index.embed_model)[0]
                hit = self.cache.get(qemb)
                if hit:
                    out.update({**hit, "cache_hit": True, "input_tokens": 0, "output_tokens": 0, "llm_calls": 0})
                    return done()

            # 4. retrieval
            s = time.perf_counter()
            if variant == "naive_pages":
                sources, route, best = self._naive_sources(q), {}, 1.0
            else:
                r = self.retriever.retrieve(q, mode=mode, k=k, filters=filters or None)
                sources, route, best = self._sources(r["hits"]), r["route"], r["best_dense"]
            T["retrieval"] = time.perf_counter() - s
            out["route"] = route
            out["best_dense"] = best
            out["retrieved"] = [x["chunk_id"] for x in sources]
            if best < self.cfg["retrieval"]["min_dense_score"] or not sources:
                out["answer"] = G.REFUSAL
                out["blocked"] = "no_evidence"
                return done()

            # 5. generation
            s = time.perf_counter()
            msgs = build(variant, q, sources, route)
            try:
                res = self.client.chat(msgs, max_tokens=300)
            except Exception as e:  # Ollama down / timeout -> graceful error, no crash
                out["answer"] = "The language model is unavailable right now; please retry."
                out["blocked"] = f"llm_error: {type(e).__name__}"
                return done()
            out["input_tokens"] += res.input_tokens
            out["output_tokens"] += res.output_tokens
            out["llm_calls"] += 1
            text = res.text
            if variant == "react":
                for _ in range(2):
                    m = ACTION.search(text)
                    if not m or "Final Answer" in text:
                        break
                    extra = self.retriever.retrieve(m.group(1), mode=mode, k=3)["hits"]
                    new = self._sources(extra, start=len(sources) + 1)
                    sources += new
                    msgs = msgs + [{"role": "assistant", "content": text[:m.end()]},
                                   {"role": "user", "content": "Observation:\n" + "\n\n".join(f"[{x['tag']}] {x['text']}" for x in new)}]
                    res = self.client.chat(msgs, max_tokens=300)
                    out["input_tokens"] += res.input_tokens
                    out["output_tokens"] += res.output_tokens
                    out["llm_calls"] += 1
                    text = res.text
                if "Final Answer:" in text:
                    text = text.split("Final Answer:", 1)[1]
            text = text.strip()
            T["generation"] = time.perf_counter() - s
            out["raw_answer"] = text

            # 6. output guardrail
            if guards:
                s = time.perf_counter()
                oc = G.output_check(text, sources)
                T["guard_out"] = time.perf_counter() - s
                out["guard_issues"] = oc["issues"]
                text = oc["answer"]
                if not oc["ok"] and self.cfg["guardrails"]["output_policy"] == "strict":
                    text = G.REFUSAL
                    out["blocked"] = "output_guard"
            out["answer"] = text
            out["sources"] = [{k2: v for k2, v in x.items() if k2 != "text"} | {"snippet": x["text"][:200]} for x in sources]
            out["cited"] = sorted(set(re.findall(r"\[(S\d+)\]", text)))

            if use_memory:
                cited = [x for x in sources if x["tag"] in out["cited"]] or sources[:1]
                self.memory.add(session, query, q, text, cited)
            if use_cache and qemb is not None:
                self.cache.put(qemb, {k2: out[k2] for k2 in ("answer", "sources", "cited", "retrieved")})
            return done()
        finally:
            if guards:
                self.dos.release()
