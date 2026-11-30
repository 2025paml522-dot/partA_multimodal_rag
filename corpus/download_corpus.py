"""Corpus collector + checker (owner: Navneet).

Usage
  python corpus/download_corpus.py --sources corpus/sources.txt --max-per-seed 25
  python corpus/download_corpus.py --check          # count, de-duplicate, report pages/slides

sources.txt lines:
  https://.../file.pdf                  direct file
  crawl https://.../listing-page        collect .pdf/.pptx links found on that page (one level)
Every file is recorded in corpus/manifest.csv (url, file, sha1, bytes) – cite this in the report as provenance.
If a site blocks scripted downloads, save the files with your browser into data/raw/ and run --check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "corpus" / "manifest.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
LINK = re.compile(r'href=["\']([^"\']+\.(?:pdf|pptx)(?:\?[^"\']*)?)["\']', re.I)


def safe_name(url: str) -> str:
    name = unquote(Path(urlparse(url).path).name)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]
    return name or hashlib.md5(url.encode()).hexdigest()[:10] + ".pdf"


def fetch(url: str, seen: set[str], writer) -> bool:
    try:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
    except Exception as e:
        print("  FAIL", url, e)
        return False
    data = r.content
    if not (data[:4] == b"%PDF" or data[:2] == b"PK"):
        print("  not a pdf/pptx:", url)
        return False
    h = hashlib.sha1(data).hexdigest()
    if h in seen:
        print("  duplicate content, skipped:", url)
        return False
    seen.add(h)
    name = safe_name(url)
    if (RAW / name).exists():
        name = f"{Path(name).stem}_{h[:6]}{Path(name).suffix}"
    (RAW / name).write_bytes(data)
    writer.writerow([url, name, h, len(data)])
    print(f"  saved {name} ({len(data)//1024} KB)")
    return True


def download(sources: Path, max_per_seed: int, delay: float):
    RAW.mkdir(parents=True, exist_ok=True)
    seen = {hashlib.sha1(p.read_bytes()).hexdigest() for p in RAW.glob("*") if p.is_file()}
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["url", "file", "sha1", "bytes"])
        for line in sources.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("crawl "):
                page = line.split(None, 1)[1]
                try:
                    html = requests.get(page, headers=UA, timeout=60).text
                except Exception as e:
                    print("crawl failed", page, e)
                    continue
                links = list(dict.fromkeys(urljoin(page, m) for m in LINK.findall(html)))
                print(f"{page}: {len(links)} links")
                got = 0
                for u in links:
                    if got >= max_per_seed:
                        break
                    got += fetch(u, seen, w)
                    time.sleep(delay)
            else:
                fetch(line, seen, w)
                time.sleep(delay)


def check():
    import pymupdf as fitz
    files = sorted(p for p in RAW.rglob("*") if p.suffix.lower() in (".pdf", ".pptx"))
    hashes, dups, pages = {}, [], 0
    for p in files:
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h in hashes:
            dups.append((p.name, hashes[h]))
        hashes[h] = p.name
        try:
            if p.suffix.lower() == ".pdf":
                with fitz.open(p) as d:
                    pages += len(d)
            else:
                from pptx import Presentation
                pages += len(Presentation(str(p)).slides)
        except Exception as e:
            print("  unreadable:", p.name, e)
    n_pdf = sum(p.suffix.lower() == ".pdf" for p in files)
    print(f"{len(files)} files ({n_pdf} PDF, {len(files) - n_pdf} PPTX), {len(hashes)} distinct, {pages} pages/slides")
    if dups:
        print("DUPLICATES (remove them – the brief forbids duplicates):", dups)
    print("OK: >=100 distinct documents" if len(hashes) >= 100 else f"NEED {100 - len(hashes)} MORE DOCUMENTS")
    ppt = [p for p in files if p.suffix.lower() == ".ppt"]
    if ppt:
        print("Convert .ppt to .pptx first (PowerPoint / LibreOffice: soffice --headless --convert-to pptx)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, default=ROOT / "corpus" / "sources.txt")
    ap.add_argument("--max-per-seed", type=int, default=25)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    else:
        download(a.sources, a.max_per_seed, a.delay)
        check()
    sys.exit(0)
