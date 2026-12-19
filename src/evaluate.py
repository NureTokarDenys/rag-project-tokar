"""Evaluation of the whole RAG system on the gold set (lab 5): Recall@5, valid citations, correct refusals.

    python src/evaluate.py [--json reports/lab-5/gold_answers.json]
    python src/evaluate.py --retrieval-only        Recall@5 only, without the generation model
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

from ask import run
from common import config, jsonl
from evaluation.recall import recall_set
from generation.rag import RAG
from retrieval.hybrid import rrf

K = 5


def recalls(rag, g):
    dense, sparse = rag.retriever.parts(g["query"])
    ids = lambda hits: [h.chunk.chunk_id for h in hits]
    lists = {"dense": ids(dense), "bm25": ids(sparse), "hybrid": ids(rrf([dense, sparse], rag.retriever.k))}
    return {name: recall_set(g["relevant"], r, K) for name, r in lists.items()}


def has_terms(text, terms):
    return all(t.lower() in text.lower() for t in terms)


def share(n, total):
    return f"{n}/{total} = {n / total:.0%}" if total else "-"


def report(res):
    pos = [d for d in res if d["type"] != "negative"]
    neg = [d for d in res if d["type"] == "negative"]

    print(f"\n== retrieval, Recall@{K} (share of relevant chunks in the top-{K}), {len(pos)} positive queries")
    types = sorted({d["type"] for d in pos}, key=["simple", "complex", "edge"].index)
    print(f"{'':<8}" + "".join(f"{t:>10}" for t in types + ["all"]))
    for name in ["dense", "bm25", "hybrid"]:
        cols = [mean(d["recall"][name] for d in pos if d["type"] == t) for t in types]
        print(f"{name:<8}" + "".join(f"{c:>10.2f}" for c in cols + [mean(d["recall"][name] for d in pos)]))
    if "status" not in res[0]:
        return

    answered = [d for d in pos if d["status"] == "answered"]
    given = [d for d in pos if d["status"] in ("answered", "uncertain")]
    print("\n== answers to the positive queries")
    print(f"statuses: " + ", ".join(f"{s} {sum(d['status'] == s for d in pos)}" for s in ["answered", "uncertain", "refused", "blocked"]))
    print(f"valid citations (contract kept) among the answers given: {share(len(answered), len(given))}")
    print(f"  kept at the first attempt: {share(sum(d['model_calls'] == 1 for d in answered), len(given))}")
    print(f"answered with valid citations among all positive queries: {share(len(answered), len(pos))}")
    print(f"a relevant chunk is cited: {share(sum(d['relevant_cited'] for d in answered), len(answered))}")
    print(f"all key terms of the reference answer present: {share(sum(d['key_terms_found'] for d in answered), len(answered))}")
    for t in types:
        ds = [d for d in answered if d["type"] == t]
        print(f"  {t:<8} relevant cited {share(sum(d['relevant_cited'] for d in ds), len(ds))}, "
              f"key terms {share(sum(d['key_terms_found'] for d in ds), len(ds))}")

    print("\n== negative queries (outside the corpus)")
    print(f"correct refusals: {share(sum(d['status'] in ('refused', 'blocked') for d in neg), len(neg))}")
    for d in neg:
        print(f"  {d['id']} {d['status']:<9} best dense {d['best_dense_similarity']:.3f}  {(d['notes'] or [''])[-1][:70]}")

    gen = [d["seconds"]["generation"] for d in res if d["model_calls"]]
    print(f"\ngeneration time: median {median(gen):.1f} s, max {max(gen):.1f} s; "
          f"second model call needed: {sum(d['model_calls'] > 1 for d in res)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, help="save every answer to this file")
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    gold = jsonl.read(config.project_path(cfg["evaluation"]["gold_set"]))
    rag = RAG(cfg)
    print(f"gold set: {cfg['evaluation']['gold_set']}, {len(gold)} queries, model {cfg['generation']['model']}, "
          f"guard {'on' if cfg['guard']['enabled'] else 'off'}\n")

    res = []
    for g in gold:
        d = {"id": g["id"], "type": g["type"], "recall": recalls(rag, g) if g["relevant"] else None}
        if not args.retrieval_only:
            d |= run(rag, g["query"])
            d["relevant_cited"] = bool(set(g["relevant"]) & set(d["cited_chunk_ids"]))
            d["key_terms_found"] = d["status"] == "answered" and has_terms(d["answer"], g["key_terms"])
            cited = " ".join(f"[{x['n']}]" for x in d["sources"] if x["cited"])
            r = f"{d['recall']['hybrid']:.2f}" if d["recall"] else "  - "
            print(f"{g['id']:<4} {g['type']:<8} R@{K} {r}  {d['status']:<9} calls {d['model_calls']}"
                  f"  {d['seconds']['generation']:5.1f} s  {cited:<16} relevant {'+' if d['relevant_cited'] else '-'}"
                  f"  terms {'+' if d['key_terms_found'] else '-'}", flush=True)
        res.append(d)

    report(res)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
