# Hybrid retrieval (semantic + BM25): reject for now

**Decision:** keep bge-m3 semantic search alone. BM25 helps questions worded like the law, but hurts questions worded the way people talk.

![MRR by alpha](alpha_sweep.png)

## Result

Better / worse = questions whose right article moved up / down against semantic alone. One question is about 3%.

| config | dev MRR (30, informal) | dev better / worse | eval MRR (34, formal) | eval better / worse |
|---|---|---|---|---|
| **semantic alone** | **0.933** | | **0.931** | |
| BM25 words, α=0.8 | 0.917 | 0 / 1 | 0.946 | 3 / 0 |
| BM25 words, RRF | 0.883 | 0 / 3 | 0.956 | 3 / 0 |
| BM25 5-grams, α=0.9 | 0.933 | 1 / 1 | 0.947 | 3 / 0 |
| BM25 5-grams, α=0.4 (best on eval) | 0.785 | 2 / 8 | 0.980 | 3 / 0 |
| bge-m3 sparse, α=0.8 | 0.944 | 1 / 1 | 0.935 | 2 / 0 |
| bge-m3 sparse, RRF | 0.873 | 1 / 5 | 0.961 | 3 / 0 |

All configs are in `sweep.csv`, and the rank of every question is in `per_question.csv`.

## Why reject
- **BM25 never beats semantic alone on the dev questions, at any α.** People write ឡាន and ប៉ូលិស; the law writes រថយន្ត and នគរបាល. Those words do not appear in the law at all, so BM25 matches on the less useful words.
- **The eval gain comes from three questions** (q11, q20, q30). The eval questions reuse the law's own wording, which favours BM25. The config that wins on eval makes 8 of 30 dev questions worse and loses the right article from the top 5 chunks for 3 of them.
- **Semantic search already delivers the article.** The right article is in the 5 chunks sent to the LLM for 63 of 64 questions. Only q30 is missed.

**The rule we set beforehand says otherwise.** It was: choose on dev, then adopt if eval MRR rises and at least 2 more questions get better than worse. bge-m3 sparse at α=0.8 passes it, barely: one question moves from rank 4 to 3 and one from 6 to 5. α=0.9 ties with it on dev and fails the rule. That is too weak to justify a second index and a separate threshold score.

If we try again, start with bge-m3 sparse: it was the only lexical source that did not lower dev MRR at α 0.5 to 0.9. Use real user questions first.

## How it was done
- **Tokens:** `khmer-nltk` words, and character n-grams. Of 2 to 5 characters, 5 was best on dev. Both were tested; BM25 on words alone scored slightly higher on dev (0.748 against 0.726).
- **BM25:** k1=1.5, b=0.75. **RRF:** k=60. Usual defaults, not tuned.
- **Equal lexical scores** (for example all 0) scale to 0, so the semantic score decides. The guard is tested, but no question here triggered it.
- **Speed:** BM25 adds under 1 ms per query (median).

## Effect on the threshold
`MIN_RETRIEVAL_SCORE=0.50` stays valid, because scoring does not change. If hybrid is ever adopted, keep the gate on the raw cosine score. The fused top score is always at least max(α, 1−α): at α=0.8 even off-topic questions score 0.80 or more.

## Limits
- The sets are small, and 3 better / 0 worse can happen by chance.
- The dev questions were written by an AI assistant to sound informal, and they decide this result. A Khmer speaker should check that they sound like real users.
- In `results.csv` the scores are for the eval questions only, so some hybrid rows rank above the baseline there. Read them together with this note.
