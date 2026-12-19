# Eval set v2: coverage and review status

`app/engine/model/eval_questions.json`, eval version **`eval-v2-120q`**: **120 questions** (the 34 original questions, unchanged, plus 86 new ones). The previous set is kept as `eval_questions_v1.json` (`eval-v1-34q`).

**Review status: unreviewed.** The 86 new questions and their `relevant_ids` were drafted by an LLM from the law text (`app/data/chapter_*.md`), without running retrieval first. A second person has not yet checked each label. Use `eval_review_sheet.csv` for the review (10 rows flagged `check_first`). Every score on this set is provisional until then.

## Per-chapter coverage

Questions per chapter, counted by the chapter of each article the question is labelled with. A question that needs articles from two chapters counts once in each; 5 question(s) do.

| Chapter | Title | Articles | Old (v1) questions | New (v2) questions | Total questions | Articles with at least one question |
|---|---|---|---|---|---|---|
| 1 | General provisions | 4 | 1 | 6 | **7** | 4/4 |
| 2 | Traffic signs | 2 | 1 | 5 | **6** | 2/2 |
| 3 | Drivers of vehicles | 20 | 16 | 14 | **30** | 14/20 |
| 4 | Lights and sound signals | 4 | 0 | 6 | **6** | 4/4 |
| 5 | Pedestrians, riders and animal handlers | 3 | 0 | 5 | **5** | 3/3 |
| 6 | Traffic accidents | 5 | 1 | 6 | **7** | 5/5 |
| 7 | Vehicle management and transport | 20 | 9 | 13 | **22** | 13/20 |
| 8 | Enforcement mechanism (national committee) | 1 | 0 | 3 | **3** | 1/1 |
| 9 | Powers of enforcement officers | 11 | 2 | 9 | **11** | 8/11 |
| 10 | Penalties | 17 | 4 | 14 | **18** | 13/17 |
| 11 | Transitional provisions | 4 | 1 | 6 | **7** | 4/4 |
| 12 | Final provisions | 1 | 0 | 3 | **3** | 1/1 |
| | **Total** | 92 | 35 | 90 | 125 (counts a two-chapter question twice) | 72/92 |

- Before this set, chapters 4, 5, 8 and 12 had **no** question, and chapter 3 had 16 of the 34. Now every chapter has at least 3 questions and the largest chapter (3) has 30 of 120.
- Chapters 8 and 12 each contain a single article, so their 3 questions all point at the same article.
- 72 of the 92 articles are the target of at least one question. The rest are not covered, so this set measures retrieval over most of the law, not all of it.
- Chapters with 3 to 7 questions are too small to compare reliably one by one.

## Question types

A question can have several tags; the 34 old questions are untagged. Counts below are for the 86 new questions only (`types` field).

| Type | New questions | Meaning |
|---|---|---|
| everyday | 38 | informal driver wording |
| paraphrase | 24 | rewording of the article text |
| penalty | 19 | fines, prison or points |
| amended | 11 | involves an amended (`-new`) article |
| two-article | 11 | answer needs both labelled articles |

Whole set: 15 questions have more than one `relevant_id`, and 18 touch an amended (`-new`) article (8 of the 8 amended articles are targets). Scoring counts a question as a hit when **any** labelled id is retrieved, so a two-article question is not harder to score than a single-article one.

## Independence from other question sets

- No exact duplicate between this set, `train_questions.json` and `threshold_questions.json` (checked in code). A semantic check found seven near-copies (similarity 0.90 or higher); they were rewritten. A later text comparison still found close copies in `train_questions.json` of some original and dev questions, so 20 training questions were reworded. Some questions remain topical neighbours (0.85 to 0.89) because they ask about the same article in different words.
- Never train or tune on this file. Choose thresholds and hybrid settings on `threshold_questions.json`.

## How to change this set

Changing any question or label changes `meta.eval_version` in `eval_questions.json`. Then re-run `python rescore.py` in `app/engine/model` (it covers every model, bge-m3 included), and compare only `results.csv` rows with the same `eval_version`.
