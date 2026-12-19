# Embedding model comparison: bge-m3 vs gte-multilingual-base vs multilingual-e5-base

Which embedding model retrieves the right law article best for Khmer road-traffic questions?
All models were run through the same notebook pipeline (`app/engine/model/common.py`), so the only thing that differs is the model.

## 1. Setup

| | |
|---|---|
| Task | Given a Khmer question, rank law articles (មាត្រា); the correct article should be near the top |
| Eval set | `eval_questions.json`, 34 questions (1 question is about 3%) |
| Corpus | 115 chunks built from the parsed articles |
| Chunking | `v1-article-maxchars1500` (same chunk text and content hash `566159e4e5a70ba1` for all models; e5's `info.json` appends its passage prefix to the stored hash) |
| Scoring | Cosine similarity on normalised vectors; chunks are collapsed to unique articles in rank order |
| Hardware | CPU only (`DEVICE = "cpu"`), batch size 8 |
| Max length | 1024 tokens for bge-m3 and gte; 512 for e5 (its limit) |
| Prefixes | None for bge-m3 and gte; `query: ` / `passage: ` for e5 (required by that model) |

Metrics are article-level. A question counts as a hit at K if any relevant article is in the top K articles.

## 2. Models

| | bge-m3 | gte-multilingual-base | multilingual-e5-base |
|---|---|---|---|
| Checkpoint | `BAAI/bge-m3` | `Alibaba-NLP/gte-multilingual-base` | `intfloat/multilingual-e5-base` |
| Revision | HF default | pinned to `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` (see caveats) | HF default |
| Parameters | 568M | 305M | 278M |
| Embedding dimension | 1024 | 768 | 768 |
| Max input length used | 1024 | 1024 | 512 |
| Custom remote code | no | yes (`trust_remote_code=True`) | no |

## 3. Retrieval quality

| Metric | bge-m3 | gte-multilingual-base | multilingual-e5-base |
|---|---|---|---|
| Recall@1 | **0.9118** (31/34) | 0.8529 (29/34) | 0.5294 (18/34) |
| Recall@3 | **0.9118** (31/34) | **0.9118** (31/34) | 0.6765 (23/34) |
| Recall@5 | **0.9706** (33/34) | 0.9118 (31/34) | 0.6765 (23/34) |
| MRR | **0.9314** | 0.8905 | 0.6214 |

### Per-question differences

Rank of the correct article (lower is better; 1 = top result). Only questions where the three models do not all agree are listed. The other 18 questions have identical ranks in all three models.

| Question | Correct article | bge-m3 | gte | e5 |
|---|---|---|---|---|
| q10 | article-8-new | 1 | 1 | 2 |
| q11 | article-8-new | 4 | 2 | 7 |
| q12 | article-8-new, article-90-new | 1 | 1 | 3 |
| q14 | article-26 | 1 | 1 | 2 |
| q16 | article-62 | 1 | 1 | 15 |
| q17 | article-51 | 1 | 1 | 53 |
| q18 | article-18 | 1 | 1 | 6 |
| q19 | article-24 | 1 | 1 | 13 |
| q20 | article-16 | 4 | 11 | 20 |
| q23 | article-19 | 1 | 7 | 2 |
| q25 | article-25 | 1 | 1 | 2 |
| q27 | article-14 | 1 | 2 | 21 |
| q29 | article-6 | 1 | 1 | 11 |
| q30 | article-7 | 6 | 24 | 17 |
| q31 | article-69 | 1 | 1 | 31 |
| q34 | article-1, article-2 | 1 | 1 | 24 |

- **bge-m3 vs gte:** 29 of 34 identical. Of the 5 that differ (q11, q20, q23, q27, q30), bge-m3 wins 4 and gte wins 1 (q11).
- **bge-m3 vs e5:** bge-m3 is better on all 16 questions where they differ, and e5 never beats it.
- **gte vs e5:** gte is better on 14 of the 16 listed questions. e5 is better on q23 and q30.

## 4. Cost (CPU)

Each model was measured in its own fresh process: 3 passes over the 34 questions, one query at a time after a warm-up, as in serving. RAM is the process memory added by loading the model and running one encode (torch and sentence-transformers already imported).

| | bge-m3 | gte-multilingual-base | multilingual-e5-base |
|---|---|---|---|
| Parameters | 568M | 305M | 278M |
| Embed 115 chunks | 219.3 s | 58.3 s | 63.2 s |
| Query latency, median | 207.8 ms | 78.9 ms | **60.7 ms** |
| Query latency, p95 | 284.1 ms | 89.0 ms | **65.4 ms** |
| RAM added by model | 1511 MB | 1554 MB | **637 MB** |

bge-m3 is about 2.6x slower per query than gte and 3.4x slower than e5. These replace an earlier, noisier measurement (made in notebook kernels on a busy laptop), in which gte and e5 looked much slower.

## 5. Summary table (for slides)

| | bge-m3 | gte-multilingual-base | multilingual-e5-base |
|---|---|---|---|
| Recall@1 | **0.912** | 0.853 | 0.529 |
| Recall@5 | **0.971** | 0.912 | 0.676 |
| MRR | **0.931** | 0.891 | 0.621 |
| Dimension | 1024 | 768 | 768 |
| Parameters | 568M | 305M | 278M |
| Query latency (median, CPU) | 208 ms | 79 ms | **61 ms** |
| Corpus embed time | 219 s | **58 s** | 63 s |
| RAM added by model | 1511 MB | 1554 MB | **637 MB** |
| Needs remote code | no | yes | no |

## 6. Recommendation: champion model

**Champion: bge-m3.** It has the best quality on every metric, and it never ranks the correct article below e5 on any question.

**Speed vs quality tradeoff:**

| Model | Quality (MRR) | Query latency | Verdict |
|---|---|---|---|
| bge-m3 | **0.931** | 208 ms | Best quality, slowest. About 0.2 s per query is fine for a chat UI where the LLM answer takes seconds. |
| gte-multilingual-base | 0.891 | 79 ms | Runner-up. 2.6x faster per query for 0.04 lower MRR (about 2 questions out of 34). Needs `trust_remote_code` and a pinned revision. |
| multilingual-e5-base | 0.621 | **61 ms** | Fastest and lightest (637 MB) but Recall@1 falls to 0.53. Not acceptable for a legal Q&A that must cite the right article. |

- Retrieval accuracy decides whether the answer cites the right article, and the LLM call dominates total response time. So the extra ~130 ms per query of bge-m3 over gte is a small price for the better ranking.
- **Switch to gte only if** CPU serving cost or latency becomes a real constraint. It keeps most of the quality at about a third of the latency.
- **Drop e5-base**: faster, but the accuracy loss is too large.
- The bge-m3 vs gte quality gap is small on 34 questions. A larger eval set would make this choice firmer.

## 6c. Cutting bge-m3 vectors to 512 / 256 dimensions

Vectors were truncated (first d values, re-normalised) with no re-embedding. Notebook: `app/engine/model/bge-m3-truncate/bge-m3-truncate.ipynb`; one `results.csv` row per dimension.

| Dimensions | Recall@1 | Recall@3 | Recall@5 | MRR | Vector size | Query latency |
|---|---|---|---|---|---|---|
| 1024 (full) | 0.912 | 0.912 | 0.971 | 0.931 | 4 KB | 208 ms |
| 512 | 0.912 | 0.941 | 0.971 | 0.937 | 2 KB | 208 ms |
| 256 | 0.912 | 0.971 | 0.971 | 0.934 | 1 KB | 208 ms |

- **Quality is unchanged within noise.** Only q10, q11, q20 and q30 change rank, in both directions (q30 gets worse at 256: rank 6 to 13). That is 1 to 2 questions out of 34.
- **No speed gain.** Latency is the 568M-parameter encoder, which runs in full before truncation, so the latency, RAM and params columns are copied from the `bge-m3` row. Searching 115 vectors takes about 0.13 ms at any dimension.
- Use truncation only to save vector storage or search time on a much larger corpus. bge-m3 is not trained for truncation, so re-check on a larger eval set first.

## 6d. Fine-tuning multilingual-e5-base

- **Checkpoint:** `intfloat/multilingual-e5-base`, fine-tuned with `app/engine/model/finetune.py` (folder `multilingual-e5-base-ft/`).
- **Training data:** `train_questions.json`, 101 Khmer questions over all 92 articles, drafted by an LLM from article titles and openings (needs a native-speaker review). No eval or dev question is in it (checked in code).
- **Settings:** MultipleNegativesRankingLoss, learning rate 1e-5, 2 epochs, batch 8, training max length 512, batches never repeat an article. Mean loss 1.10 then 0.52. Training took about 10 minutes on CPU.

| | e5-base (untuned) | e5-base (fine-tuned) | bge-m3 (untuned) |
|---|---|---|---|
| Eval Recall@1 | 0.529 | **0.882** | 0.912 |
| Eval Recall@5 | 0.676 | **0.971** | 0.971 |
| Eval MRR | 0.621 | **0.913** | 0.931 |
| Dev MRR (30 informal and formal questions) | 0.446 | **0.830** | 0.933 |
| Query latency / RAM / params | 61 ms / 637 MB / 278M | same (same architecture) | 208 ms / 1511 MB / 568M |

- **Eval per question:** 15 questions improve, none get worse, 19 are unchanged. Only q20 is still outside the top 5.
- **Dev per question:** 17 improve, 5 get worse (d01, d02, d03, d14, d15), 8 unchanged. The dev set includes short, informal questions, where fine-tuned e5 is still clearly behind bge-m3 (0.83 vs 0.93).
- **Caveat: the training questions cover the same articles the eval and dev questions ask about** (only the questions differ). The gain therefore shows that the model learns to match new wordings to these articles, not that it generalises to unseen articles. A stricter test would train without the eval and dev articles.
- Fine-tuned bge-m3 was not run: training needs about 11 GB of memory, and only 7 GB was free.

### Fine-tuning gte-multilingual-base (same recipe)

Same data and settings as e5-base (learning rate 1e-5, 2 epochs, batch 8), except **training max length 256** instead of 512: the first run at 512 was killed (out of memory) after one step. Mean loss 0.30 then 0.16. Pinned revision `9bbca17d9273fd0d03d5725c7a4b0f6b45142062`, `trust_remote_code=True`.

| | gte (untuned) | gte (fine-tuned) | e5-base (fine-tuned) | bge-m3 (untuned) |
|---|---|---|---|---|
| Eval Recall@1 | 0.853 | **0.912** | 0.882 | 0.912 |
| Eval Recall@5 | 0.912 | 0.912 | **0.971** | **0.971** |
| Eval MRR | 0.891 | 0.922 | 0.913 | **0.931** |
| Dev MRR | 0.836 | 0.869 | 0.830 | **0.933** |
| Query latency | 79 ms | 79 ms | 61 ms | 208 ms |

- **Eval per question:** 4 improve, 1 gets worse (q11: rank 2 to 8), the rest unchanged. q11, q20 and q30 are still outside the top 5.
- **Dev per question:** 4 improve, 2 get worse (d08, d15).
- The gain is small (about 2 questions at Recall@1) and the same caveat applies: the training questions cover the eval and dev articles. Fine-tuned gte does not beat untuned bge-m3.

## 6b. Not done yet

- **Fine-tuned bge-m3** (`bge-m3-ft`) is not done (memory). `multilingual-e5-base-ft` is done (section 6d).
- **Dimension truncation** is now done (section 6c).
- **Other candidates** from `doc/guideline.md`: `multilingual-e5-large` and `LaBSE`.

## 7. Caveats

- **Small eval set.** With 34 questions, the bge-m3 vs gte gap is about 2 questions at Recall@1 and Recall@5. Treat it as a small but consistent edge, supported by MRR and the 4-to-1 split on differing questions. The gap to e5 (13 questions at Recall@1) is large enough not to depend on this.
- **e5 input truncation.** e5 has 512 positions. 12 of the 115 chunks are longer than 512 tokens (longest 574), so their ends are cut. That affects only 10% of chunks and by a small amount, so it is unlikely to explain the whole gap, but it was not tested separately. The cause of e5's weaker result on Khmer was not investigated.
- **RAM figures are approximate.** They are process memory after one encode, in a fresh process. Model weights may be memory-mapped, so a figure can undercount (bge-m3 at 568M fp32 parameters would be about 2.3 GB if fully resident) or include library overhead (gte). Use them to compare models, not as exact limits.
- **Latency is from one machine.** Numbers come from a laptop CPU with other apps open; re-run on the serving machine before sizing hardware.
- **gte revision pin.** The `main` branch of the gte repo now uses a native `gte` model type that the installed `transformers` 4.46.3 does not recognise. The model was therefore pinned to the earlier commit that ships its own code (`trust_remote_code=True`). Read that code before enabling it.
- **Semantic retrieval only.** No hybrid BM25 and no `MIN_RETRIEVAL_SCORE` threshold were applied. Per the project order (model, then hybrid, then threshold), the threshold must be re-tuned if the model changes.

## 8. Reproduce

- Notebooks: `app/engine/model/bge-m3/bge-m3.ipynb`, `app/engine/model/gte-multilingual-base/gte-multilingual-base.ipynb`, `app/engine/model/multilingual-e5-base/multilingual-e5-base.ipynb`
- Results: `app/engine/model/results.csv` (one row per model, same `chunking_version`)
- Run on CPU with kernel `Python (khmer-doc)`. Latency and RAM were measured with a fresh-process script and stored in `results.csv` via `common.record_perf`; the bge-m3 and gte notebooks also have a latency cell (section 4).
