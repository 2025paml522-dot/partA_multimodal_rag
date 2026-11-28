"""Chunking strategies (E2 compares 'fixed' vs 'structure').

fixed     : concatenate all text of a page, split every N chars with overlap (naive baseline).
structure : keep paragraphs together under their heading, pack up to max_chars, never cross a
            page boundary; tables split by row groups with the header repeated; one chunk per image.
Every chunk carries the page + section so the answer can cite doc and page.
"""
from __future__ import annotations

import hashlib


def _cid(doc_id: str, page: int, modality: str, i: int, strategy: str) -> str:
    return f"{doc_id}|p{page}|{modality}|{strategy}|{i}"


def _table_chunks(el: dict, rows_per_chunk: int, strategy: str, idx: int) -> list[dict]:
    lines = el["text"].split("\n")
    header, body = lines[:2], lines[2:]
    cap = el.get("extra", {}).get("caption", "")
    out = []
    for j in range(0, max(1, len(body)), rows_per_chunk):
        part = body[j:j + rows_per_chunk]
        txt = (f"Table: {cap}\n" if cap else "Table:\n") + "\n".join(header + part)
        out.append({**_base(el), "chunk_id": _cid(el["doc_id"], el["page"], "table", idx + j, strategy),
                    "text": txt})
    return out


def _base(el: dict) -> dict:
    return {"doc_id": el["doc_id"], "page": el["page"], "modality": el["modality"],
            "section": el.get("section", ""), "crop": el.get("extra", {}).get("crop", "")}


def chunk_elements(elements: list[dict], strategy: str, cfg: dict) -> list[dict]:
    cc = cfg["chunking"]
    rows = cc["table_rows_per_chunk"]
    chunks: list[dict] = []
    by_page: dict[tuple, list[dict]] = {}
    for el in elements:
        by_page.setdefault((el["doc_id"], el["page"]), []).append(el)

    for (doc_id, page), els in by_page.items():
        texts = [e for e in els if e["modality"] == "text"]
        others = [e for e in els if e["modality"] != "text"]
        for k, e in enumerate(others):
            if e["modality"] == "table":
                chunks += _table_chunks(e, rows, strategy, k * 1000)
            else:
                chunks.append({**_base(e), "chunk_id": _cid(doc_id, page, "image", k, strategy), "text": e["text"]})

        if strategy == "fixed":
            full = "\n".join(e["text"] for e in texts)
            size, ov = cc["fixed"]["size_chars"], cc["fixed"]["overlap_chars"]
            for i, s in enumerate(range(0, max(1, len(full)), size - ov)):
                piece = full[s:s + size]
                if piece.strip():
                    chunks.append({"doc_id": doc_id, "page": page, "modality": "text",
                                   "section": texts[0].get("section", "") if texts else "", "crop": "",
                                   "chunk_id": _cid(doc_id, page, "text", i, strategy), "text": piece})
        else:
            mx, mn = cc["structure"]["max_chars"], cc["structure"]["min_chars"]
            buf, sec, i = [], "", 0

            def flush():
                nonlocal buf, i
                txt = "\n".join(buf).strip()
                if txt:
                    head = f"[{sec}]\n" if sec and not txt.startswith(sec) else ""
                    chunks.append({"doc_id": doc_id, "page": page, "modality": "text", "section": sec,
                                   "crop": "", "chunk_id": _cid(doc_id, page, "text", i, strategy),
                                   "text": head + txt})
                    i += 1
                buf = []

            for e in texts:
                if e.get("extra", {}).get("heading") and sum(map(len, buf)) >= mn:
                    flush()
                sec = e.get("section", sec)
                if sum(map(len, buf)) + len(e["text"]) > mx and buf:
                    flush()
                buf.append(e["text"])
            flush()
    # drop exact duplicates (headers/footers repeated on every page)
    seen, uniq = set(), []
    for c in chunks:
        h = hashlib.md5(c["text"].encode()).hexdigest()
        if h in seen or len(c["text"].strip()) < 25:
            continue
        seen.add(h)
        uniq.append(c)
    return uniq
