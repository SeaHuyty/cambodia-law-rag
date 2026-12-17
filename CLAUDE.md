# CLAUDE.md

Khmer road-traffic-law Q&A: retrieve relevant law articles (RAG), then answer in plain Khmer. Pipeline is in `doc/methodology.md`.

## Layout
- `app/main.py`, `app/database.py` (ChromaDB), `app/engine/embedding.py`: FastAPI serving + embedding.
- `app/web/`: Vue + Vite chat UI. `npm run build` there outputs `dist/`, which FastAPI serves at `/static/`.
- `app/engine/configs/network_configs.yml`: serving model name/dim/max_length, Chroma settings.
- `app/data/chapter_*.md`: source text. `app/data/articles.json`: parsed articles (generated).
- `app/engine/scripts/prepare_dataset.py`: markdown -> `articles.json`.
- `app/engine/model/`: model-comparison notebooks. **Read `doc/guideline.md` before touching anything there.**

## Commands
Use the venv's python explicitly (its `pip`/script shebangs are stale):
- Install: `venv/bin/python -m pip install -r requirements.txt`
- Regenerate articles: `venv/bin/python -m app.engine.scripts.prepare_dataset` (from project root)
- Serve: `venv/bin/python -m uvicorn app.main:app`
- Notebooks: kernel `Python (khmer-doc)`; run on CPU (`DEVICE = "cpu"`), MPS runs out of memory.

## Rules
- Text is Khmer: keep UTF-8, don't "normalize" or transliterate it; article numbers use Khmer digits in source, ints in JSON.
- Chunking, `eval_questions.json` and `articles.json` are shared across all model experiments. Changing them invalidates `results.csv`; bump `CHUNKING_VERSION` and re-run every model.
- Don't commit generated embeddings (`vectors.npy`, `chunks.json`, `info.json`), `data/chroma`, `.env`, or `venv/`.
- Notebooks: clear outputs/tracebacks before committing.
- Answers must come only from retrieved law text and cite the article (មាត្រា); never invent law.

## Retrieval experiments (threshold, hybrid BM25, new/fine-tuned models)
When helping with this work, check these and tell the user plainly when one is broken, before they open a PR:
- Order: model choice -> hybrid -> threshold. A threshold tuned before the model/scoring is final must be re-tuned.
- Never edit `eval_questions.json` to add negatives or training data. Off-topic/unanswerable questions go in `app/engine/model/eval_negatives.json`; training pairs in `train_questions.json`. Never train or tune on `eval_questions.json` questions.
- Every config compared gets its own `results.csv` row (same `chunking_version`), including the baseline (semantic only / untuned model). No comparison from averages alone: show per-question changes; the eval set is ~34 questions, so 1 question ≈ 3%.
- `MIN_RETRIEVAL_SCORE` (`app/services/llm.py`): state whether it gates on top-1 or filters each chunk. Choose it from a sweep over in-domain + negative questions (false-refusal vs false-answer), document the value and why, and set it via `.env.example`, not only the code default.
- Hybrid: Khmer has no spaces; BM25 needs a Khmer word segmenter or char n-grams (say which). Per-query min-max makes top-1 always 1.0, so never apply an absolute threshold to the fused score; guard divide-by-zero when all BM25 scores are equal. Sweep alpha 0..1 (1.0 = semantic baseline) and include RRF as a baseline.
- Models: name the exact HF checkpoint. Report CPU query latency and RAM, not just dimension. Follow `doc/guideline.md` for fine-tuning.
- Multiple laws: one Chroma collection per law, chosen by the UI's law selector (`law_id` sent with the question). Every collection must use the same embedding model and chunking version. Never hard-code "traffic" in new code (prompt, refusal, UI text, collection name); read it from the law config. Citations name the law and the article.
- PR must include: notebook with outputs cleared, `results.csv` rows, and a short note (what was tried, what won, why). No generated embeddings or `.env`.
