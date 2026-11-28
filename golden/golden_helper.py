"""Golden-set helper (owner: Navneet).

  python golden/golden_helper.py sample --modality table --n 15   # show candidate chunks to write questions from
  python golden/golden_helper.py validate                          # check golden_set.csv before running evals

Write each question YOURSELF after opening the real page (doc_id, page) – the helper only points you to
pages that contain tables / charts. Rules (brief section 3.4 / 6):
  >= 30 questions, ~10 text + ~10 table + ~10 image/chart; split ~50% dev / ~50% test;
  never tune prompts on the test split; keywords = the must-have numbers/facts, ';' separated.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mmrag.config import load_config  # noqa: E402

cfg = load_config()


def sample(modality, n, seed):
    p = Path(cfg["paths"]["work_dir"]) / f"chunks_{cfg['retrieval']['active_chunking']}.jsonl"
    chunks = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    pool = [c for c in chunks if c["modality"] == modality and len(c["text"]) > 150]
    random.Random(seed).shuffle(pool)
    seen = set()
    for c in pool:
        if c["doc_id"] in seen:          # spread over documents
            continue
        seen.add(c["doc_id"])
        print("=" * 100)
        print(f"doc_id={c['doc_id']}  page={c['page']}  modality={modality}  crop={c.get('crop','')}")
        print(c["text"][:900])
        if len(seen) >= n:
            break


def validate():
    g = pd.read_csv(cfg["paths"]["golden_set"], dtype=str).fillna("")
    g = g[~g["qid"].str.startswith("EXAMPLE")]
    ok = True
    inv = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "corpus_inventory.csv")
    pages = dict(zip(inv["doc_id"].astype(str), inv["pages"]))
    for _, r in g.iterrows():
        if r["doc_id"] not in pages:
            print(f"{r['qid']}: doc_id '{r['doc_id']}' not in corpus"); ok = False; continue
        for pg in str(r["page"]).split(";"):
            if not pg.strip().isdigit() or not (1 <= int(pg) <= pages[r["doc_id"]]):
                print(f"{r['qid']}: bad page {pg}"); ok = False
        if r["modality"] not in ("text", "table", "image"):
            print(f"{r['qid']}: modality must be text/table/image"); ok = False
        if r["split"] not in ("dev", "test"):
            print(f"{r['qid']}: split must be dev/test"); ok = False
    print(g["modality"].value_counts().to_string(), "\n", g["split"].value_counts().to_string())
    if len(g) < 30:
        print(f"Only {len(g)} questions – need >= 30"); ok = False
    if g["qid"].duplicated().any():
        print("duplicate qids"); ok = False
    print("VALID" if ok else "FIX THE ISSUES ABOVE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "validate"])
    ap.add_argument("--modality", default="table")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sample(a.modality, a.n, a.seed) if a.cmd == "sample" else validate()
