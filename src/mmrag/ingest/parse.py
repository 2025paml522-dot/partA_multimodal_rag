"""Task A1 – multimodal parsing of PDFs and PPTX into typed elements.

Element = {doc_id, page, modality(text|table|image), text, section, bbox, extra}

PDF  : PyMuPDF text blocks (heading detection by font size), page.find_tables() -> markdown,
       embedded raster images -> OCR (+ optional VLM caption),
       vector charts (no raster!) found with page.cluster_drawings() -> rendered crop -> OCR/VLM,
       scanned pages (no text layer) -> full-page OCR.
PPTX : python-pptx titles/text frames, tables -> markdown, native charts -> series data as a table,
       pictures -> OCR (+ optional VLM caption).
"""
from __future__ import annotations

import hashlib
import io
import re
import statistics
import time
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

CAPTION_RE = re.compile(r"^\s*(chart|figure|fig\.?|exhibit|graph|table|diagram)\s*[\w.\-:]*", re.I)

_ocr = None


def ocr_image(img_bytes: bytes) -> str:
    """RapidOCR (ONNX, CPU, pip-installable). Returns lines top-to-bottom."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    try:
        res, _ = _ocr(img_bytes)
    except Exception:
        return ""
    if not res:
        return ""
    res = sorted(res, key=lambda r: (round(float(r[0][0][1]) / 12), float(r[0][0][0])))
    return " ".join(str(r[1]) for r in res if float(r[2]) > 0.5)


def vlm_caption(client, img_bytes: bytes, model: str, context: str = "") -> str:
    prompt = ("Describe this figure from an Indian financial/regulatory report for search indexing. "
              "State the chart type, title, axes, series names, the main trend and any key values you can read. "
              f"Nearby caption: {context[:200]}. Max 80 words, plain text.")
    try:
        r = client.chat([{"role": "user", "content": prompt}], model=model, images=[img_bytes], max_tokens=160)
        return r.text.strip()
    except Exception as e:  # VLM is optional – never fail ingestion because of it
        return ""


def table_to_markdown(rows: list[list]) -> str:
    rows = [[("" if c is None else re.sub(r"\s+", " ", str(c)).strip()) for c in r] for r in rows if r]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _near_caption(blocks: list[dict], bbox: fitz.Rect, max_gap: float = 60) -> str:
    best, best_d = "", 1e9
    for b in blocks:
        if not CAPTION_RE.match(b["text"]):
            continue
        r = fitz.Rect(b["bbox"])
        d = min(abs(r.y1 - bbox.y0), abs(r.y0 - bbox.y1))
        if d < max_gap and d < best_d and (r.x0 < bbox.x1 and r.x1 > bbox.x0):
            best, best_d = b["text"][:250], d
    return best


def _overlaps(r: fitz.Rect, rects: list[fitz.Rect], thr: float = 0.5) -> bool:
    for o in rects:
        inter = r & o
        if not inter.is_empty and inter.get_area() > thr * min(r.get_area(), o.get_area()):
            return True
    return False


class Parser:
    def __init__(self, cfg: dict, client=None):
        self.cfg = cfg
        self.ic = cfg["ingest"]
        self.client = client
        self.vlm_used = 0
        self.crop_dir = Path(cfg["paths"]["work_dir"]) / "crops"
        self.crop_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ images
    def _image_element(self, doc_id, page, img_bytes, bbox, caption, kind, stats):
        h = hashlib.md5(img_bytes).hexdigest()[:12]
        if h in self._seen_hashes:            # repeated logos / footers
            stats["images_dup_skipped"] += 1
            return None
        self._seen_hashes.add(h)
        crop_path = self.crop_dir / f"{doc_id}_p{page}_{h}.png"
        crop_path.write_bytes(img_bytes)
        ocr = ocr_image(img_bytes) if self.ic["enable_ocr"] else ""
        desc = ""
        if (self.ic["enable_vlm"] and self.client is not None and self.vlm_used < self.ic["vlm_max_images"]):
            desc = vlm_caption(self.client, img_bytes, self.cfg["ollama"]["vlm"], caption)
            self.vlm_used += 1
        stats["ocr_chars"] += len(ocr)
        if not (caption or ocr or desc):
            stats["images_empty"] += 1
            return None
        text = f"[{kind}] {caption}".strip()
        if desc:
            text += f"\nDescription: {desc}"
        if ocr:
            text += f"\nText in image (OCR): {ocr[:1500]}"
        return {"doc_id": doc_id, "page": page, "modality": "image", "text": text,
                "bbox": list(bbox) if bbox else None,
                "extra": {"kind": kind, "caption": caption, "crop": str(crop_path.name),
                          "ocr_chars": len(ocr), "vlm": bool(desc)}}

    # ------------------------------------------------------------------ PDF
    def parse_pdf(self, path: Path) -> tuple[list[dict], dict]:
        doc_id = path.stem
        els: list[dict] = []
        stats = dict(doc_id=doc_id, file=path.name, kind="pdf", pages=0, text_blocks=0, tables=0,
                     images=0, vector_charts=0, scanned_pages=0, images_dup_skipped=0, images_empty=0,
                     ocr_chars=0, chars=0, error="")
        self._seen_hashes: set[str] = set()
        doc = fitz.open(path)
        stats["pages"] = len(doc)
        stats["title"] = (doc.metadata or {}).get("title", "") or ""
        img_budget = self.ic["max_images_per_doc"]
        section = ""
        for pno, page in enumerate(doc, start=1):
            pd = page.get_text("dict")
            spans = [s for b in pd["blocks"] if b.get("type") == 0 for l in b["lines"] for s in l["spans"]]
            sizes = [s["size"] for s in spans if s["text"].strip()]
            med = statistics.median(sizes) if sizes else 10
            blocks = []
            for b in pd["blocks"]:
                if b.get("type") != 0:
                    continue
                txt = " ".join(s["text"] for l in b["lines"] for s in l["spans"]).strip()
                if not txt:
                    continue
                mx = max(s["size"] for l in b["lines"] for s in l["spans"])
                bold = any("bold" in s["font"].lower() for l in b["lines"] for s in l["spans"])
                blocks.append({"text": re.sub(r"\s+", " ", txt), "bbox": b["bbox"],
                               "heading": (mx > med * 1.2 or bold) and len(txt) < 120})

            # tables
            table_rects = []
            try:
                tabs = page.find_tables()
                for t in tabs.tables:
                    rows = t.extract()
                    if len(rows) < 2 or max(len(r) for r in rows) < 2:
                        continue
                    md = table_to_markdown(rows)
                    if len(md) < 30:
                        continue
                    r = fitz.Rect(t.bbox)
                    table_rects.append(r)
                    cap = _near_caption(blocks, r)
                    els.append({"doc_id": doc_id, "page": pno, "modality": "table", "section": section,
                                "text": md, "bbox": list(r),
                                "extra": {"caption": cap, "n_rows": len(rows), "n_cols": len(rows[0])}})
                    stats["tables"] += 1
            except Exception as e:
                stats["error"] += f"p{pno} tables: {e}; "

            # text blocks (outside tables)
            for b in blocks:
                r = fitz.Rect(b["bbox"])
                if _overlaps(r, table_rects):
                    continue
                if b["heading"]:
                    section = b["text"][:120]
                els.append({"doc_id": doc_id, "page": pno, "modality": "text", "section": section,
                            "text": b["text"], "bbox": list(r), "extra": {"heading": b["heading"]}})
                stats["text_blocks"] += 1
                stats["chars"] += len(b["text"])

            # scanned page -> full page OCR
            if sum(len(b["text"]) for b in blocks) < 40 and page.get_images():
                pix = page.get_pixmap(dpi=150)
                txt = ocr_image(pix.tobytes("png")) if self.ic["enable_ocr"] else ""
                if txt:
                    els.append({"doc_id": doc_id, "page": pno, "modality": "text", "section": section,
                                "text": txt, "bbox": None, "extra": {"ocr_page": True}})
                    stats["scanned_pages"] += 1
                    stats["ocr_chars"] += len(txt)
                continue

            # raster images
            for img in page.get_images(full=True):
                if img_budget <= 0:
                    break
                xref = img[0]
                try:
                    rects = page.get_image_rects(xref)
                    bbox = rects[0] if rects else None
                    if bbox is not None and (bbox.width < self.ic["min_image_px"] or bbox.height < self.ic["min_image_px"]):
                        continue
                    pix = fitz.Pixmap(doc, xref)
                    if pix.width < self.ic["min_image_px"] or pix.height < self.ic["min_image_px"]:
                        continue
                    if pix.n - pix.alpha >= 4:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    cap = _near_caption(blocks, bbox) if bbox else ""
                    el = self._image_element(doc_id, pno, pix.tobytes("png"), bbox, cap, "Image", stats)
                    if el:
                        el["section"] = section
                        els.append(el)
                        stats["images"] += 1
                        img_budget -= 1
                except Exception as e:
                    stats["error"] += f"p{pno} img: {e}; "

            # vector charts (layout detection via drawing clusters)
            if self.ic["detect_vector_charts"] and img_budget > 0:
                try:
                    drawings = page.get_drawings()
                    if len(drawings) >= self.ic["min_chart_drawings"]:
                        parea = page.rect.get_area()
                        for cr in page.cluster_drawings(drawings=drawings):
                            cr = fitz.Rect(cr)
                            if cr.get_area() < 0.04 * parea or cr.get_area() > 0.9 * parea:
                                continue
                            if _overlaps(cr, table_rects, 0.3):
                                continue
                            clip = cr + (-15, -25, 15, 15)
                            png = page.get_pixmap(clip=clip, dpi=150).tobytes("png")
                            cap = _near_caption(blocks, cr, 80)
                            el = self._image_element(doc_id, pno, png, cr, cap, "Chart", stats)
                            if el:
                                el["section"] = section
                                els.append(el)
                                stats["vector_charts"] += 1
                                img_budget -= 1
                except Exception as e:
                    stats["error"] += f"p{pno} charts: {e}; "
        doc.close()
        return els, stats

    # ------------------------------------------------------------------ PPTX
    def parse_pptx(self, path: Path) -> tuple[list[dict], dict]:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        doc_id = path.stem
        prs = Presentation(str(path))
        els: list[dict] = []
        stats = dict(doc_id=doc_id, file=path.name, kind="pptx", pages=len(prs.slides), text_blocks=0,
                     tables=0, images=0, vector_charts=0, scanned_pages=0, images_dup_skipped=0,
                     images_empty=0, ocr_chars=0, chars=0, error="",
                     title=prs.core_properties.title or "")
        self._seen_hashes = set()

        def walk(shapes):
            for sh in shapes:
                if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                    yield from walk(sh.shapes)
                else:
                    yield sh

        for sno, slide in enumerate(prs.slides, start=1):
            title = slide.shapes.title.text.strip() if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
            texts = []
            for sh in walk(slide.shapes):
                try:
                    if sh.has_text_frame and sh.text_frame.text.strip():
                        texts.append(sh.text_frame.text.strip())
                    if getattr(sh, "has_table", False) and sh.has_table:
                        rows = [[c.text for c in r.cells] for r in sh.table.rows]
                        els.append({"doc_id": doc_id, "page": sno, "modality": "table", "section": title,
                                    "text": table_to_markdown(rows), "bbox": None,
                                    "extra": {"caption": title, "n_rows": len(rows)}})
                        stats["tables"] += 1
                    if getattr(sh, "has_chart", False) and sh.has_chart:
                        ch = sh.chart
                        cats = list(ch.plots[0].categories) if ch.plots else []
                        rows = [["Series"] + [str(c) for c in cats]]
                        for p in ch.plots:
                            for s in p.series:
                                rows.append([s.name] + [str(v) for v in s.values])
                        ctitle = ch.chart_title.text_frame.text if ch.has_title else title
                        els.append({"doc_id": doc_id, "page": sno, "modality": "image", "section": title,
                                    "text": f"[Chart] {ctitle}\nChart data:\n{table_to_markdown(rows)}",
                                    "bbox": None, "extra": {"kind": "native_chart", "caption": ctitle}})
                        stats["vector_charts"] += 1
                    if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        blob = sh.image.blob
                        if sh.width and sh.width / 12700 < self.ic["min_image_px"] / 2:
                            continue
                        el = self._image_element(doc_id, sno, blob, None, title, "Image", stats)
                        if el:
                            el["section"] = title
                            els.append(el)
                            stats["images"] += 1
                except Exception as e:
                    stats["error"] += f"s{sno}: {e}; "
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
                texts.append("Speaker notes: " + slide.notes_slide.notes_text_frame.text.strip())
            body = "\n".join(t for t in texts if t != title)
            if body or title:
                els.append({"doc_id": doc_id, "page": sno, "modality": "text", "section": title,
                            "text": (title + "\n" + body).strip(), "bbox": None, "extra": {}})
                stats["text_blocks"] += 1
                stats["chars"] += len(body)
        return els, stats

    def parse(self, path: Path) -> tuple[list[dict], dict]:
        t0 = time.perf_counter()
        suf = path.suffix.lower()
        if suf == ".pdf":
            els, st = self.parse_pdf(path)
        elif suf == ".pptx":
            els, st = self.parse_pptx(path)
        else:
            raise ValueError(f"unsupported file type {suf} (convert .ppt to .pptx first)")
        st["parse_s"] = round(time.perf_counter() - t0, 2)
        return els, st
