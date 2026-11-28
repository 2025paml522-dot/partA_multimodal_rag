"""E1 – ingestion over the whole corpus. Produces the preprocessing record.

Outputs (data/work):
  elements/<doc_id>.jsonl      parsed elements (cached: re-runs skip parsed docs)
  chunks_<strategy>.jsonl      chunks with ontology metadata for each chunking strategy
results/:
  corpus_inventory.csv         one row per document (pages, tables, images, charts, OCR chars, time)
  ingestion_stats.json         corpus totals for the report (E1)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..llm import get_client
from ..ontology import doc_metadata, load_ontology, topics_for
from .chunk import chunk_elements
from .parse import Parser

SUPPORTED = {".pdf", ".pptx"}


def ingest_corpus(limit: int | None = None, force: bool = False, verbose: bool = True) -> dict:
    cfg = load_config()
    onto = load_ontology()
    raw = Path(cfg["paths"]["raw_dir"])
    work = Path(cfg["paths"]["work_dir"])
    (work / "elements").mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in SUPPORTED)
    if limit:
        files = files[:limit]
    parser = Parser(cfg, client=get_client(cfg) if cfg["ingest"]["enable_vlm"] else None)
    inv_rows, all_elements = [], []
    t0 = time.perf_counter()
    for n, f in enumerate(files, 1):
        cache = work / "elements" / f"{f.stem}.jsonl"
        meta_cache = work / "elements" / f"{f.stem}.meta.json"
        if cache.exists() and meta_cache.exists() and not force:
            els = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
            st = json.loads(meta_cache.read_text(encoding="utf-8"))
        else:
            try:
                els, st = parser.parse(f)
            except Exception as e:
                st = {"doc_id": f.stem, "file": f.name, "error": f"FAILED: {e}", "pages": 0}
                els = []
            first_text = " ".join(e["text"] for e in els[:40])
            st.update(doc_metadata(f.name, st.get("title", ""), first_text, onto))
            cache.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in els), encoding="utf-8")
            meta_cache.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        if verbose:
            print(f"[{n}/{len(files)}] {f.name}: pages={st.get('pages')} tables={st.get('tables')} "
                  f"images={st.get('images')} charts={st.get('vector_charts')} {st.get('error','')[:80]}")
        for e in els:
            e["_meta"] = {k: st.get(k) for k in ("doc_type", "publisher", "year", "doc_topics")}
        all_elements += els
        inv_rows.append(st)

    inv = pd.DataFrame(inv_rows)
    res = Path(cfg["paths"]["results_dir"])
    inv.to_csv(res / "corpus_inventory.csv", index=False)

    stats = {"documents": len(inv), "pdf": int((inv.get("kind") == "pdf").sum()) if len(inv) else 0,
             "pptx": int((inv.get("kind") == "pptx").sum()) if len(inv) else 0}
    for col in ("pages", "text_blocks", "tables", "images", "vector_charts", "scanned_pages", "ocr_chars",
                "images_dup_skipped"):
        stats[col] = int(inv[col].fillna(0).sum()) if col in inv else 0
    stats["docs_with_tables"] = int((inv.get("tables", pd.Series(dtype=int)).fillna(0) > 0).sum())
    stats["docs_with_images_or_charts"] = int(((inv.get("images", 0) + inv.get("vector_charts", 0)).fillna(0) > 0).sum()) if len(inv) else 0
    stats["failed_docs"] = int(inv["error"].fillna("").str.startswith("FAILED").sum()) if "error" in inv else 0
    stats["by_doc_type"] = inv["doc_type"].value_counts().to_dict() if "doc_type" in inv else {}
    stats["by_publisher"] = inv["publisher"].value_counts().to_dict() if "publisher" in inv else {}
    stats["parse_seconds_total"] = round(time.perf_counter() - t0, 1)

    for strategy in ("fixed", "structure"):
        chunks = chunk_elements(all_elements, strategy, cfg)
        meta_by_doc = {e["doc_id"]: e["_meta"] for e in all_elements}
        for c in chunks:
            m = meta_by_doc.get(c["doc_id"], {})
            c.update({"doc_type": m.get("doc_type", "other"), "publisher": m.get("publisher", "other"),
                      "year": m.get("year", 0), "sensitivity": "public",
                      "topics": topics_for(c["text"], onto) or (m.get("doc_topics") or [])[:2]})
        with open(work / f"chunks_{strategy}.jsonl", "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        mods = pd.Series([c["modality"] for c in chunks]).value_counts().to_dict()
        stats[f"chunks_{strategy}"] = {"total": len(chunks), **mods,
                                       "avg_chars": int(sum(len(c["text"]) for c in chunks) / max(1, len(chunks)))}
    (res / "ingestion_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(stats, indent=2))
    return stats


def load_chunks(strategy: str) -> list[dict]:
    cfg = load_config()
    p = Path(cfg["paths"]["work_dir"]) / f"chunks_{strategy}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
