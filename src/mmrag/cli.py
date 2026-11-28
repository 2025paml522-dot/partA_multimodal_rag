"""Command line entry point. Run from the partA_multimodal_rag folder:

  python run.py ingest [--limit N] [--force]      E1 parse corpus, inventory, chunks
  python run.py index [--all]                     build vector + BM25 index (--all = 2 embeddings x 2 chunkings, E2)
  python run.py ask "question" [--variant jinja2] [--mode hybrid_onto]
  python run.py chat                              interactive multi-turn chat with memory
  python run.py e2                                embedding x chunking comparison (needs index --all)
  python run.py e3                                text-only vs multimodal vs hybrid vs ontology retrieval
  python run.py e4                                scripted multi-turn memory demo -> results/memory_transcript.md
  python run.py e5 [--syn 10]                     golden-set eval + automatic eval + agreement + failure candidates
  python run.py e7 [--n 30]                       prompt ablation (all variants + naive baseline)
  python run.py e8 [--iters 3]                    self-improving prompt loop (dev -> test)
  python run.py e6 [--n 10] [--runs 5]            consistency + latency + guard overhead -> benchmark.csv
  python run.py e9                                guardrail test table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description="Group 7 multimodal RAG")
    ap.add_argument("cmd")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--variant", default="jinja2")
    ap.add_argument("--mode", default="hybrid_onto")
    ap.add_argument("--n", type=int, default=0, help="limit number of golden questions (0 = all)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--syn", type=int, default=10)
    a = ap.parse_args(argv)
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])

    if a.cmd == "ingest":
        from .ingest.pipeline import ingest_corpus
        ingest_corpus(limit=a.limit, force=a.force)

    elif a.cmd == "index":
        from .retrieval import Index
        combos = ([(e, s) for e in cfg["ollama"]["embed_models"] for s in ("fixed", "structure")] if a.all
                  else [(cfg["retrieval"]["active_embed"], cfg["retrieval"]["active_chunking"])])
        for e, s in combos:
            print(f"building index embed={e} chunking={s}")
            n = Index(e, s, cfg).build()
            print(f"  {n} chunks indexed")

    elif a.cmd == "ask":
        from .rag import RAGSystem
        r = RAGSystem().answer(a.text, variant=a.variant, mode=a.mode)
        print(json.dumps({k: r.get(k) for k in ("answer", "blocked", "cited", "sources", "input_tokens", "output_tokens", "timing_s", "route")}, indent=2, ensure_ascii=False))

    elif a.cmd == "chat":
        from .rag import RAGSystem
        rag = RAGSystem()
        print("Ask questions about the corpus (empty line to quit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            r = rag.answer(q, session="cli", variant=a.variant)
            print(f"Bot: {r['answer']}")
            for s in r.get("sources", []):
                if s["tag"] in r.get("cited", []):
                    print(f"   [{s['tag']}] {s['doc_id']} p.{s['page']} ({s['modality']})")
            print(f"   (rewritten: {r.get('standalone_query')}) tokens {r['input_tokens']}/{r['output_tokens']} {r['timing_s']['total']}s")

    elif a.cmd == "e4":
        from .rag import RAGSystem
        rag = RAGSystem()
        script = Path(cfg["paths"]["golden_set"]).parent / "memory_dialogue.txt"
        turns = [l.strip() for l in script.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        md = ["# E4 – Multi-turn memory transcript\n"]
        for i, q in enumerate(turns, 1):
            r = rag.answer(q, session="e4", variant=a.variant)
            cites = ", ".join(f"{s['doc_id']} p.{s['page']} ({s['modality']})" for s in r.get("sources", []) if s["tag"] in r.get("cited", []))
            md.append(f"**Turn {i} – user:** {q}\n\n*Rewritten stand-alone query:* {r.get('standalone_query')}\n\n"
                      f"**Assistant:** {r['answer']}\n\n*Sources:* {cites or '-'} | tokens {r['input_tokens']}/{r['output_tokens']} | {r['timing_s']['total']} s\n")
        (res / "memory_transcript.md").write_text("\n".join(md), encoding="utf-8")
        print("\n".join(md))

    elif a.cmd in ("e2", "e3"):
        from .evaluate import retrieval_eval
        if a.cmd == "e2":
            combos = [(e, s) for e in cfg["ollama"]["embed_models"] for s in ("fixed", "structure")]
            print(retrieval_eval(combos, modes=("hybrid_onto",), tag="e2_embed_chunking").to_string())
        else:
            print(retrieval_eval(tag="e3_modes").to_string())

    elif a.cmd == "e5":
        from .evaluate import (agreement, answer_eval, failure_candidates, load_golden, retrieval_eval,
                               synthetic_qa)
        from .rag import RAGSystem
        rag = RAGSystem()
        g = load_golden()
        g = g.head(a.n) if a.n else g
        df, s = answer_eval(rag, a.variant, g, tag="e5_golden")
        ag = agreement(df)
        syn = synthetic_qa(a.syn) if a.syn else pd.DataFrame()
        syn_ret = retrieval_eval(modes=("hybrid_onto",), golden=syn, tag="e5_synthetic") if len(syn) else pd.DataFrame()
        gold_ret = retrieval_eval(modes=("hybrid_onto",), golden=g, tag="e5_golden")
        fails = failure_candidates(df)
        out = {"golden_answer_metrics": s, "auto_vs_golden_agreement": ag,
               "retrieval_golden": gold_ret.to_dict("records"), "retrieval_synthetic": syn_ret.to_dict("records")}
        (res / "e5_summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(json.dumps(out, indent=2, default=str))
        print(fails.to_string())

    elif a.cmd == "e7":
        from .evaluate import answer_eval, load_golden
        from .prompts import VARIANTS
        from .rag import RAGSystem
        rag = RAGSystem()
        g = load_golden("test") if (load_golden()["split"] == "test").any() else load_golden()
        g = g.head(a.n) if a.n else g
        rows = []
        for v in VARIANTS + ["naive_pages"]:
            _, s = answer_eval(rag, v, g, reference_free=False, tag=f"e7_{v}")
            rows.append(s)
            pd.DataFrame(rows).to_csv(res / "e7_ablation.csv", index=False)
        print(pd.DataFrame(rows).to_string())

    elif a.cmd == "e8":
        from .optimize import optimize
        from .rag import RAGSystem
        s = optimize(RAGSystem(), iterations=a.iters)
        print(json.dumps({k: v for k, v in s.items() if k != "iterations"}, indent=2, ensure_ascii=False))

    elif a.cmd == "e6":
        from .evaluate import consistency, guard_overhead, load_golden, pctl
        from .prompts import VARIANTS
        from .rag import RAGSystem
        rag = RAGSystem()
        g = load_golden()
        gsub = g.head(a.n) if a.n else g
        abl = pd.read_csv(res / "e7_ablation.csv") if (res / "e7_ablation.csv").exists() else pd.DataFrame()
        rows = []
        variants = VARIANTS + (["optimized"] if (Path(__file__).parent / "prompts" / "optimized.json").exists() else []) + ["naive_pages"]
        for v in variants:
            c = consistency(rag, v, a.runs, gsub)
            row = {"variant": v, **{k: c[k] for k in ("identical_retrieval", "identical_answer")}}
            if len(abl) and v in set(abl["variant"]):
                row.update(abl[abl["variant"] == v].iloc[0].to_dict())
            rows.append(row)
            pd.DataFrame(rows).to_csv(res / "benchmark.csv", index=False)
            print(row)
        go = guard_overhead(rag, gsub)
        summary = {"guard_total_s_mean": round(go["guard_total_s"].mean(), 4), "guard_total_s_max": round(go["guard_total_s"].max(), 4),
                   "e2e_p50_with_guards": pctl(go["total_with_s"].tolist(), 50), "e2e_p95_with_guards": pctl(go["total_with_s"].tolist(), 95),
                   "e2e_p50_without": pctl(go["total_without_s"].tolist(), 50), "e2e_p95_without": pctl(go["total_without_s"].tolist(), 95)}
        (res / "e6_guard_overhead_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(pd.DataFrame(rows).to_string())
        print(summary)

    elif a.cmd == "e9":
        from .evaluate import guardrail_tests
        from .rag import RAGSystem
        print(guardrail_tests(RAGSystem()).to_string())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
