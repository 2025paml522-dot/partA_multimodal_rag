"""Task A2 – vector store (Chroma), BM25, hybrid fusion, ontology routing, modality balancing.

Retrieval modes (E3 compares them):
  text_dense   baseline: dense search over TEXT chunks only (what a text-only RAG would do)
  dense        dense search over text + table + image chunks
  hybrid       dense + BM25, Reciprocal Rank Fusion
  hybrid_onto  hybrid + ontology router (topic / modality / publisher / year boosts) + per-modality cap
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from .config import load_config
from .ingest.pipeline import load_chunks
from .llm import get_client
from .ontology import load_ontology, route_query

TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("the a an of in on for to and or is are was were be by with as at from that this what which how "
           "did does do it its into than then there their per cent".split())


def tokenize(t: str) -> list[str]:
    return [w for w in TOK.findall(t.lower()) if w not in STOP]


class Index:
    """One index = (embedding model key, chunking strategy)."""

    def __init__(self, embed_key: str | None = None, strategy: str | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        r = self.cfg["retrieval"]
        self.embed_key = embed_key or r["active_embed"]
        self.strategy = strategy or r["active_chunking"]
        self.embed_model = self.cfg["ollama"]["embed_models"][self.embed_key]
        self.client = get_client(self.cfg)
        self.name = f"chunks_{self.embed_key}_{self.strategy}"
        idx_dir = Path(self.cfg["paths"]["index_dir"])
        self.db = chromadb.PersistentClient(path=str(idx_dir / "chroma"))
        self.bm25_path = idx_dir / f"{self.name}.bm25.pkl"
        self.col = None
        self.chunks: dict[str, dict] = {}
        self.bm25 = None
        self.bm25_ids: list[str] = []

    # ------------------------------------------------------------- build
    def build(self, batch: int = 64, verbose: bool = True) -> int:
        chunks = load_chunks(self.strategy)
        try:
            self.db.delete_collection(self.name)
        except Exception:
            pass
        self.col = self.db.create_collection(self.name, metadata={"hnsw:space": "cosine"})
        for s in range(0, len(chunks), batch):
            b = chunks[s:s + batch]
            # embed with a light metadata prefix so tables/images are findable by section/caption
            texts = [f"{c['section']}\n{c['text']}"[:4000] for c in b]
            embs = self.client.embed(texts, self.embed_model)
            self.col.add(ids=[c["chunk_id"] for c in b], embeddings=embs, documents=[c["text"] for c in b],
                         metadatas=[{"doc_id": c["doc_id"], "page": int(c["page"]), "modality": c["modality"],
                                     "doc_type": c["doc_type"], "publisher": c["publisher"],
                                     "year": int(c["year"] or 0), "section": c["section"][:200],
                                     "topics": ",".join(c["topics"]), "crop": c.get("crop", "")} for c in b])
            if verbose and (s // batch) % 10 == 0:
                print(f"  embedded {s + len(b)}/{len(chunks)} with {self.embed_model}")
        ids = [c["chunk_id"] for c in chunks]
        bm = BM25Okapi([tokenize(f"{c['section']} {c['text']}") for c in chunks])
        with open(self.bm25_path, "wb") as f:
            pickle.dump({"ids": ids, "bm25": bm}, f)
        return len(chunks)

    def load(self):
        if self.col is None:
            self.col = self.db.get_collection(self.name)
            with open(self.bm25_path, "rb") as f:
                d = pickle.load(f)
            self.bm25, self.bm25_ids = d["bm25"], d["ids"]
            self.chunks = {c["chunk_id"]: c for c in load_chunks(self.strategy)}
        return self

    # ------------------------------------------------------------- search
    def dense(self, query: str, k: int, where: dict | None = None) -> list[tuple[str, float]]:
        q = self.client.embed([query], self.embed_model)[0]
        res = self.col.query(query_embeddings=[q], n_results=k, where=where or None)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def sparse(self, query: str, k: int, modality: str | None = None) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            cid = self.bm25_ids[i]
            if modality and self.chunks[cid]["modality"] != modality:
                continue
            if scores[i] <= 0:
                break
            out.append((cid, float(scores[i])))
            if len(out) >= k:
                break
        return out


class Retriever:
    def __init__(self, index: Index | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.index = (index or Index(cfg=self.cfg)).load()
        self.onto = load_ontology()
        self.r = self.cfg["retrieval"]

    def retrieve(self, query: str, mode: str = "hybrid_onto", k: int | None = None,
                 filters: dict | None = None) -> dict:
        k = k or self.r["top_k"]
        ck = self.r["candidate_k"]
        route = route_query(query, self.onto) if mode == "hybrid_onto" else {}
        where = None
        if mode == "text_dense":
            where = {"modality": "text"}
        if filters:  # explicit metadata filters (e.g. publisher=RBI) from UI / follow-up context
            conds = [{key: v} for key, v in filters.items()] + ([where] if where else [])
            where = conds[0] if len(conds) == 1 else {"$and": conds}

        dense = self.index.dense(query, ck, where)
        best_dense = max((s for _, s in dense), default=0.0)
        if mode in ("text_dense", "dense"):
            fused = {cid: s for cid, s in dense}
        else:
            sparse = self.index.sparse(query, ck, "text" if mode == "text_dense" else None)
            fused: dict[str, float] = {}
            for lst in (dense, sparse):
                for rank, (cid, _) in enumerate(lst):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.r["rrf_k"] + rank + 1)
            if filters:
                fused = {c: s for c, s in fused.items()
                         if all(str(self.index.chunks[c].get(fk)) == str(fv) for fk, fv in filters.items())}

        if mode == "hybrid_onto":
            for cid in list(fused):
                c = self.index.chunks[cid]
                boost = 1.0
                if route["topics"] and set(route["topics"]) & set(c["topics"]):
                    boost += 0.15
                if route["modality"] and c["modality"] == route["modality"]:
                    boost += 0.20
                if route["publisher"] and c["publisher"] == route["publisher"]:
                    boost += 0.10
                if route["year"] and c["year"] == route["year"]:
                    boost += 0.10
                fused[cid] *= boost

        ranked = sorted(fused.items(), key=lambda x: -x[1])
        hits, per_mod = [], {}
        cap = self.r["per_modality_cap"] if mode == "hybrid_onto" else k
        for cid, s in ranked:
            c = self.index.chunks[cid]
            if per_mod.get(c["modality"], 0) >= cap:
                continue
            per_mod[c["modality"]] = per_mod.get(c["modality"], 0) + 1
            hits.append({**c, "score": round(s, 5)})
            if len(hits) >= k:
                break
        return {"hits": hits, "route": route, "best_dense": round(best_dense, 4), "mode": mode}
