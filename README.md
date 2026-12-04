# Part A – Multimodal Document Retrieval System (Group 7)

**Domain:** Indian banking, finance and regulatory publications (RBI, SEBI, NPCI, Ministry of Finance,
listed-bank investor presentations). **Target user:** BFSI analysts / compliance consultants at an IT-services
firm who must answer questions such as "what was the GNPA ratio of PSBs in March 2025?" or "what does the
UPI-growth chart in the NPCI deck show?" with a page-level citation. **Why RAG, not fine-tuning:** the facts
live in hundreds of frequently updated PDFs/decks, answers must cite page and source, and the numbers sit in
tables and charts – retrieval keeps answers current and verifiable; no training is needed.

Members: Biju Krishna · Navneet Kashyap · Parveen Kumar . Kammadanam Sowmya 

## Run it

```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct && ollama pull qwen3:8b && ollama pull nomic-embed-text && ollama pull mxbai-embed-large
python corpus/download_corpus.py --check      # 100+ files in data/raw
python run.py ingest                          # E1
python run.py index --all                     # 2 embeddings x 2 chunkings
python run.py ask "What was the GNPA ratio of scheduled commercial banks in March 2025?"
python run.py chat                            # multi-turn with memory
python run.py e2 | e3 | e4 | e5 | e7 | e8 | e6 | e9
python tests/smoke_test.py                    # offline test, no Ollama needed
```
Or open `notebooks/PartA_Group7_MultimodalRAG.ipynb` (Colab T4 or local Jupyter) and run top to bottom.

## Constraint → design decision map (Task A3)

| ID | Requirement | Design decision | Evidence file |
|---|---|---|---|
| FR1 | ≥100 PDFs/PPTs | `download_corpus.py` + manifest; `ingest` caches per document so the run is restartable | `results/corpus_inventory.csv`, `ingestion_stats.json` |
| FR2 | text, tables, images searchable | PyMuPDF blocks; `find_tables` → markdown chunks with header repeated; raster images + vector charts (drawing clusters) → RapidOCR + caption (+ optional VLM); PPTX native chart → data table; modality stored as metadata | worked examples cell; `retrieval_e3_modes.csv` per-modality recall |
| FR3 | P95 < 90 s | 7B model, top-5 chunks (≤1,200 chars each), no image tokens at query time (OCR done at ingestion), temp 0, semantic cache | `answers_*.csv`, `benchmark.csv` P50/P95 |
| FR4 | DoS + guardrails < 6 s | all checks are regex/lexical (ms); no extra LLM call; rate limit + concurrency semaphore | `guard_overhead.csv`, `e6_guard_overhead_summary.json` |
| FR5 | self-improving prompts | critique-and-rewrite + bootstrapped few-shot loop on dev split, held-out test | `self_improve_log.json`, `self_improve_iterations.csv` |
| NFR1 | consistency (5 runs) | temperature 0 + fixed seed; deterministic retrieval (fixed index, stable sort); cache off during test | `consistency_*.csv`, `benchmark.csv` |
| NFR2 | token-optimised | OCR text instead of images, layout crops, ontology router, top-k chunks vs naive whole pages | `e7_ablation.csv` (`naive_pages` row = baseline) |

## Layout

```
corpus/       download_corpus.py, sources.txt, manifest.csv      ontology/ontology.yaml   metadata ontology
src/mmrag/    ingest/ (parse, chunk, pipeline), retrieval.py, memory.py, guardrails.py,
              prompts/ (answer.j2, fewshot.yaml, variants), rag.py, evaluate.py, optimize.py, cli.py
golden/       golden_set.csv, golden_helper.py, memory_dialogue.txt
docs/         hld.png, lld_classes.png, sequence.png (+ .mmd sources)
results/      every table/figure for the report       notebooks/   Colab notebook
```
