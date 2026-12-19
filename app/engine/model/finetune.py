"""Fine-tune one embedding model on train_questions.json, then score it like every other model.

    python finetune.py multilingual-e5-base            # -> folder multilingual-e5-base-ft/
    python finetune.py bge-m3 --batch 4 --train-max-len 256

Rules (doc/guideline.md): train only on train_questions.json (never eval_questions.json or
threshold_questions.json), MultipleNegativesRankingLoss, low LR, 1-3 epochs. Chunks and eval set are
unchanged, so the `-ft` row in results.csv is comparable with the untuned row.
Run from this folder (app/engine/model) with the venv python, on CPU.
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common

BASES = {  # folder name -> (checkpoint, query prefix, passage prefix, eval max_length, remote code, revision)
    "bge-m3": ("BAAI/bge-m3", "", "", 1024, False, None),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: ", 512, False, None),
    "gte-multilingual-base": ("Alibaba-NLP/gte-multilingual-base", "", "", 1024, True,
                              "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"),
}


def load_set(fname):
    return json.load(open(HERE / fname, encoding="utf-8"))["questions"]


def make_batches(pairs, batch_size, rng):
    """Shuffle, then fill batches so no passage or article repeats inside one batch (in-batch
    negatives must be real negatives)."""
    pool = pairs[:]
    rng.shuffle(pool)
    batches = []
    while pool:
        cur, art, rest = [], set(), []
        for p in pool:
            if len(cur) < batch_size and p["article"] not in art:
                cur.append(p); art.add(p["article"])
            else:
                rest.append(p)
        batches.append(cur)
        pool = rest
    return [b for b in batches if len(b) > 1]  # a batch of 1 has no negatives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", choices=BASES)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--train-max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ckpt, qp, pp, eval_len, trc, rev = BASES[a.base]
    name = f"{a.base}-ft"
    out = HERE / name
    out.mkdir(exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    chunks = common.build_chunks(common.load_articles())
    eval_q, dev_q, train_q = common.load_questions(), load_set("threshold_questions.json"), load_set("train_questions.json")
    held = {q["question"].strip() for q in eval_q + dev_q}
    assert not any(q["question"].strip() in held for q in train_q), "train overlaps eval/dev questions"
    by_art = {}
    for i, c in enumerate(chunks):
        by_art.setdefault(c["metadata"]["article_id"], []).append(i)

    from sentence_transformers import SentenceTransformer, losses
    model = SentenceTransformer(ckpt, device="cpu", trust_remote_code=trc, revision=rev,
                                config_kwargs={"trust_remote_code": True} if trc else None)
    model.max_seq_length = a.train_max_len

    # positive passage = the chunk of the right article the untuned model finds closest (articles split into
    # several chunks do not always answer from chunk 1)
    texts = [qp + q["question"] for q in train_q]
    qv = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    need = sorted({i for q in train_q for i in by_art[q["relevant_ids"][0]] if len(by_art[q["relevant_ids"][0]]) > 1})
    cv = dict(zip(need, model.encode([pp + chunks[i]["embed_text"] for i in need], normalize_embeddings=True)))
    pairs = []
    for q, v in zip(train_q, qv):
        ids = by_art[q["relevant_ids"][0]]
        best = ids[0] if len(ids) == 1 else max(ids, key=lambda i: float(v @ cv[i]))
        pairs.append({"q": qp + q["question"], "p": pp + chunks[best]["embed_text"], "article": q["relevant_ids"][0]})
    print(f"{len(pairs)} training pairs, {a.epochs} epochs, lr {a.lr}, batch {a.batch}, train max_len {a.train_max_len}")

    loss_fn = losses.MultipleNegativesRankingLoss(model)  # scale 20, cosine, in-batch negatives
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = sum(len(make_batches(pairs, a.batch, random.Random(a.seed + e))) for e in range(a.epochs))
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    model.train()
    t0, step, log = time.time(), 0, []
    for ep in range(a.epochs):
        ep_loss = []
        for b in make_batches(pairs, a.batch, random.Random(a.seed + ep)):
            feats = [model.tokenize([x["q"] for x in b]), model.tokenize([x["p"] for x in b])]
            loss = loss_fn(feats, None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            ep_loss.append(loss.item()); step += 1
            print(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": ep + 1, "mean_loss": round(float(np.mean(ep_loss)), 4)})
    model.eval()
    model.save(str(out / "ft_model"))
    del model, opt

    # ---- score exactly like the untuned model: same chunks, same eval set, same max_length ----
    path = str(out / "ft_model")
    vectors, info = common.embed_chunks(name, path, chunks, passage_prefix=pp, max_length=eval_len, batch_size=8,
                                        device="cpu", force=True, trust_remote_code=trc)
    res = {}
    for label, qs in (("eval", eval_q), ("dev", dev_q)):
        qvec = common.embed_queries(path, qs, query_prefix=qp, max_length=eval_len, device="cpu",
                                    trust_remote_code=trc)
        res[label] = common.evaluate(vectors, chunks, qvec, qs)
    info["model_name"] = f"{ckpt} (fine-tuned)"
    common.append_result(info, res["eval"]["metrics"])
    base_row = next((r for r in common._read_results() if r["name"] == a.base), None)
    if base_row and base_row.get("latency_ms_median"):  # same architecture and size, so same CPU cost
        common.record_perf(name, {k: base_row[k] for k in common.PERF_COLS})
    json.dump({"base": ckpt, "epochs": a.epochs, "lr": a.lr, "batch": a.batch, "train_max_len": a.train_max_len,
               "n_pairs": len(pairs), "loss": log, "eval": res["eval"]["metrics"], "dev": res["dev"]["metrics"],
               "eval_ranks": {d["id"]: d["rank"] for d in res["eval"]["details"]},
               "dev_ranks": {d["id"]: d["rank"] for d in res["dev"]["details"]}},
              open(out / "train_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("EVAL", res["eval"]["metrics"]); print("DEV ", res["dev"]["metrics"])


if __name__ == "__main__":
    main()
