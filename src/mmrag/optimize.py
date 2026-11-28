"""Task A5 / E8 – self-improving prompt (critique-and-rewrite + bootstrapped few-shot, DSPy-style).

Loop (optimised on the DEV split only):
  1. evaluate current prompt state on dev  -> per-question correctness/faithfulness (LLM judge)
  2. critic LLM reads the worst failures + current instructions -> diagnosis + rewritten instructions
  3. bootstrap demos: pick up to 2 dev questions the system already answered correctly & faithfully
     (shortest first, to save tokens) as in-context examples   (DSPy BootstrapFewShot idea)
  4. evaluate candidate on dev; keep it only if dev score does not drop (hill climbing)
Reports the held-out TEST score of the baseline and of the final prompt.
Log -> results/self_improve_log.json ; final prompt -> src/mmrag/prompts/optimized.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .config import load_config
from .evaluate import answer_eval, load_golden, py
from .llm import get_client
from .prompts import DEFAULT_INSTRUCTIONS, HERE

STATE = HERE / "optimized.json"

CRITIC = """You improve the instruction block of a retrieval-augmented QA prompt for Indian financial/regulatory documents.
Current instructions:
<<<
{instr}
>>>
Failures on the development set (question / reference / system answer / grader note):
{fails}

Diagnose the common cause in <=2 sentences, then rewrite the instructions to fix it.
Hard constraints for the new instructions: keep the rule to cite tags like [S1]; keep the exact refusal sentence
"I could not find evidence for this in the document collection."; keep answers <=3 sentences; at most 130 words;
general rules only (do NOT copy any specific question or number).
Return ONLY JSON: {{"diagnosis": "...", "change": "<one line summary of what you changed>", "instructions": "..."}}"""


def _score(df: pd.DataFrame) -> float:
    c = pd.to_numeric(df["correctness"], errors="coerce").fillna(0).mean()
    f = pd.to_numeric(df["faithful"], errors="coerce").fillna(0).mean()
    return float(round(0.7 * c + 0.3 * f, 4))


def _write(state: dict):
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def optimize(rag, iterations: int = 3, max_fail: int = 4) -> dict:
    cfg = load_config()
    client = get_client(cfg)
    dev, test = load_golden("dev"), load_golden("test")
    assert len(dev) and len(test), "golden set needs split=dev and split=test rows"
    log = []

    state = {"instructions": DEFAULT_INSTRUCTIONS, "examples": []}
    _write(state)
    df, s = answer_eval(rag, "optimized", dev, reference_free=False, tag="opt_iter0_dev")
    best, best_score = dict(state), _score(df)
    log.append({"iteration": 0, "change": "baseline (default instructions, no demos)", "accepted": True,
                "dev_score": best_score, "dev_correctness": s["correctness"], "avg_in_tokens": s["avg_in_tokens"],
                "instructions": state["instructions"], "examples": []})
    print(f"iter 0 dev score {best_score}")

    for it in range(1, iterations + 1):
        df["_s"] = pd.to_numeric(df["correctness"], errors="coerce").fillna(0)
        fails = df.sort_values("_s").head(max_fail)
        ftxt = "\n".join(f"- Q: {r.question}\n  Ref: {r.reference}\n  Sys: {r.answer[:300]}\n  Note: {r.judge_reason}"
                         for r in fails.itertuples())
        msgs = [{"role": "user", "content": CRITIC.format(instr=best["instructions"], fails=ftxt)}]
        try:
            r = client.chat(msgs, model=cfg["ollama"]["judge_llm"], json_mode=True, max_tokens=600, think=False)
            d = json.loads(re.search(r"\{.*\}", r.text, re.S).group(0))
            new_instr = d["instructions"].strip()
            if "[S" not in new_instr or "could not find evidence" not in new_instr:
                new_instr += ("\nCite every claim with its tag, e.g. [S1]. If the sources do not contain the answer, reply exactly: "
                              "\"I could not find evidence for this in the document collection.\"")
            change, diagnosis = d.get("change", ""), d.get("diagnosis", "")
        except Exception as e:
            new_instr, change, diagnosis = best["instructions"], f"critic failed ({e}); demos only", ""
        good = df[(pd.to_numeric(df["correctness"], errors="coerce") >= 1) & (pd.to_numeric(df["faithful"], errors="coerce") >= 1)]
        good = good.assign(_l=good["answer"].str.len()).sort_values("_l").head(2)
        demos = [{"question": q, "answer": a} for q, a in zip(good["question"], good["answer"])] or best["examples"]
        cand = {"instructions": new_instr, "examples": demos}
        _write(cand)
        cdf, cs = answer_eval(rag, "optimized", dev, reference_free=False, tag=f"opt_iter{it}_dev")
        cscore = _score(cdf)
        accepted = bool(cscore >= best_score)
        log.append({"iteration": it, "diagnosis": diagnosis, "change": change + f" + {len(demos)} bootstrapped demos",
                    "accepted": accepted, "dev_score": cscore, "dev_correctness": cs["correctness"],
                    "avg_in_tokens": cs["avg_in_tokens"], "instructions": new_instr, "examples": demos})
        print(f"iter {it} dev score {cscore} ({'accepted' if accepted else 'rejected'})")
        if accepted:
            best, best_score, df = cand, cscore, cdf

    # held-out test: baseline vs optimised
    _write({"instructions": DEFAULT_INSTRUCTIONS, "examples": []})
    bdf, bs = answer_eval(rag, "optimized", test, reference_free=False, tag="opt_test_baseline")
    _write(best)
    fdf, fs = answer_eval(rag, "optimized", test, reference_free=False, tag="opt_test_final")
    summary = {"iterations": log, "best_dev_score": best_score,
               "test_baseline": {"score": _score(bdf), **bs}, "test_optimized": {"score": _score(fdf), **fs},
               "final_prompt": best}
    Path(cfg["paths"]["results_dir"], "self_improve_log.json").write_text(json.dumps(py(summary), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in x.items() if k not in ("instructions", "examples")} for x in log]).to_csv(
        Path(cfg["paths"]["results_dir"], "self_improve_iterations.csv"), index=False)
    return summary
