"""Re-score every model on the current eval_questions.json using the cached chunk vectors.

Use after the eval set changes (see meta.eval_version). No chunk is re-embedded and nothing is trained:
only the questions are embedded. Fine-tuned models are loaded from <name>-ft/ft_model/.
Writes one results.csv row per (name, eval_version). Run from this folder with the venv python, on CPU.

    python rescore.py                 # all models
    python rescore.py gte-multilingual-base multilingual-e5-base-ft
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common

GTE_REV = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"
# name -> (model path/checkpoint, query prefix, passage prefix, max_length, remote code, revision, display model_name)
CFG = {
    "bge-m3": ("BAAI/bge-m3", "", "", 1024, False, None, None),  # first: the truncated rows reuse its vectors
    "gte-multilingual-base": ("Alibaba-NLP/gte-multilingual-base", "", "", 1024, True, GTE_REV, None),
    "multilingual-e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: ", 512, False, None, None),
    "gte-multilingual-base-ft": (str(HERE / "gte-multilingual-base-ft" / "ft_model"), "", "", 1024, True, None,
                                 "Alibaba-NLP/gte-multilingual-base (fine-tuned)"),
    "multilingual-e5-base-ft": (str(HERE / "multilingual-e5-base-ft" / "ft_model"), "query: ", "passage: ", 512, False, None,
                                "intfloat/multilingual-e5-base (fine-tuned)"),
}
DIMS = {"bge-m3-dim512": 512, "bge-m3-dim256": 256}


def main(names):
    chunks, qs = common.build_chunks(common.load_articles()), common.load_questions()
    ranks = {}
    for name in names:
        if name in CFG:
            path, qp, pp, L, trc, rev, disp = CFG[name]
            vec, info = common.embed_chunks(name, path, chunks, passage_prefix=pp, max_length=L, batch_size=8,
                                            device="cpu", trust_remote_code=trc, revision=rev)  # cached: no re-embedding
            qv = common.embed_queries(path, qs, query_prefix=qp, max_length=L, device="cpu", trust_remote_code=trc, revision=rev)
            query_cache[name] = qv
            res = common.evaluate(vec, chunks, qv, qs)
            if disp:
                info["model_name"] = disp
            common.append_result(info, res["metrics"])
        else:  # bge-m3 truncated: reuse the bge-m3 vectors, embed the questions once
            d = DIMS[name]
            vec = np.load(HERE / "bge-m3" / "vectors.npy")
            info0 = json.loads((HERE / "bge-m3" / "info.json").read_text(encoding="utf-8"))
            qv = query_cache["bge-m3"] if "bge-m3" in query_cache else common.embed_queries("BAAI/bge-m3", qs, max_length=1024, device="cpu")
            query_cache["bge-m3"] = qv
            nrm = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
            res = common.evaluate(nrm(vec[:, :d]), chunks, nrm(qv[:, :d]), qs)
            info = {"name": name, "model_name": "BAAI/bge-m3", "dim": d, "n_chunks": len(chunks), "embed_seconds": "",
                    "chunking_version": info0["chunking_version"]}
            common.append_result(info, res["metrics"])
        ranks[name] = {x["id"]: x["rank"] for x in res["details"]}
        print(name, res["metrics"], flush=True)
    return ranks


query_cache = {}
if __name__ == "__main__":
    todo = sys.argv[1:] or [*CFG, *DIMS]
    path = HERE / "rescore_ranks.json"
    ids = {q["id"] for q in common.load_questions()}
    # keep models that were not re-run, unless their ranks come from another question set
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out = {n: r for n, r in saved.items() if set(r) == ids} | main(todo)
    path.write_text(json.dumps(out), encoding="utf-8")
