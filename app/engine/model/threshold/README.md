# Retrieval threshold: `MIN_RETRIEVAL_SCORE=0.50`

**Decision:** keep the top-1 gate and raise it from 0.30 to **0.50**. If the best chunk scores below 0.50 the bot refuses; otherwise all top-5 chunks go to the LLM.

Valid only for `BAAI/bge-m3`, semantic scoring, chunking `v1-article-maxchars1500`. **If the model, chunking or scoring (hybrid) changes, re-run `threshold.ipynb` and choose again.**

![Threshold sweep](threshold_sweep.png)

## Result

| threshold | real refused, dev (30) | real refused, eval (120, held out) | negatives answered (30) |
|---|---|---|---|
| 0.30 (before) | 0 | 0 | 29 (97%) |
| **0.50** | **0** | **0** | **13 (43%)** |
| 0.52 | 0 | 1 | 13 (43%) |
| 0.53 | 1 | 1 | 12 (40%) |
| 0.57 | 3 | 6 | 6 (20%) |

Re-checked on the 120-question eval set (`eval-v2-120q`): 0.50 still refuses none, but the margin is thin. The lowest eval question (q90) scores 0.503.

One dev question or negative is about 3%, so small differences mean little.

Negatives that still pass at 0.50: off-topic 0 of 10, other laws 4 of 8, traffic-like 9 of 12.

## Why 0.50
- Wrongly refusing a real question is worse: nothing later can fix it, while the LLM prompt can still refuse a negative that passes the gate.
- Rule set before looking at the scores: the highest value that refuses no dev question. That gives 0.52.
- 0.50 lets through exactly the same negatives as 0.52 and leaves more room below the lowest real question (0.528, "ចុចស៊ីផ្លេនៅជិតមន្ទីរពេទ្យបានទេ?"). This tie-break was added after seeing the sweep.

## Also tried
- **Per-chunk filter: not used.** It refuses exactly the same questions as the gate. At 0.50 it would drop only 0.4 of 5 chunks on dev questions and 0.3 on eval. From 0.51 it starts to drop the right article (eval q90; on dev, from 0.54).
- **Top-1 minus top-2 gap: not used.** It separates real questions from negatives worse than the top-1 score (AUC on dev 0.73, against 0.95). Combined with the gate it cuts negatives answered to 23%, but only by making an exception for a single dev question, so it is fitted to that question.

## Limits
- **The gate cannot catch traffic-like questions.** "How much does a licence cost?" scores 0.61, higher than some real questions. Refusing those depends on the LLM prompt, which was not tested here.
- Short, informal questions score lower than the formal eval questions (mean 0.64 against 0.67; 0.70 on the original 34).
- Zero refusals out of 150 real questions still allows a true rate of up to about 2%.
- The dev and negative questions were written by an AI assistant and checked against `articles.json`. A Khmer speaker should review them.

## Files
- `threshold.ipynb`: the experiment
- `scores.csv`: scores for every question
- `sweep.csv`: rates for every threshold
- `../threshold_questions.json`: dev questions, used to choose the value. `../eval_questions.json` was used only as a check.
- `../eval_negatives.json`: questions the law does not answer

`../results.csv` has no new row: the threshold does not change the ranking, so the `bge-m3` row stays the baseline. The notebook reproduces its metrics.
