"""Metamorphic tests of the RAG system (lab 5): no oracle is needed, only the expected relation between two outputs.

    python src/metamorphic.py [--json reports/lab-5/metamorphic.json]

MR-1  paraphrasing the query does not change Recall@5 (dense, BM25, hybrid)
MR-2  paraphrasing the query does not change the set of cited chunks
MR-3  reversing the order of the sources in the prompt does not change the set of cited chunks
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from behaviour import ask
from common import config, jsonl
from evaluation.recall import jaccard
from generation.rag import RAG
from retrieval.hybrid import rrf

K = 5
DEPTH = 20


def ranks(rag, query, chunk_id):
    dense, sparse = rag.retriever.parts(query)
    lists = {"dense": dense, "bm25": sparse, "hybrid": rrf([dense, sparse], rag.retriever.k)}
    res = {}
    for name, hits in lists.items():
        ids = [h.chunk.chunk_id for h in hits][:DEPTH]
        res[name] = ids.index(chunk_id) + 1 if chunk_id in ids else None
    return res


def hit(r):
    return r is not None and r <= K


def mr1(rag, pairs):
    print(f"\n== MR-1: Recall@{K} under paraphrase, {len(pairs)} pairs (rank of the relevant chunk, '-' = not in the top-{DEPTH})")
    rows = []
    for g in pairs:
        a, b = ranks(rag, g["query"], g["relevant"][0]), ranks(rag, g["paraphrase"], g["relevant"][0])
        rows.append({"id": g["id"], "original": a, "paraphrase": b})
        print(f"  {g['id']}  " + "   ".join(f"{n} {a[n] or '-'}->{b[n] or '-'}" for n in a))
    print(f"\n{'':<8} R@{K} orig  R@{K} para  same hit@{K}  mean |rank change|")
    for n in ["dense", "bm25", "hybrid"]:
        orig = [hit(r["original"][n]) for r in rows]
        para = [hit(r["paraphrase"][n]) for r in rows]
        same = sum(x == y for x, y in zip(orig, para))
        moves = [abs((r["original"][n] or DEPTH + 1) - (r["paraphrase"][n] or DEPTH + 1)) for r in rows]
        print(f"{n:<8} {mean(orig):>9.2f}  {mean(para):>9.2f}  {same:>5}/{len(rows)}  {mean(moves):>12.1f}")
    return rows


def overlap(rows, label):
    j = [r["cited_jaccard"] for r in rows]
    both = sum(r["relevant_cited"] == [True, True] for r in rows)
    one = sum(sum(r["relevant_cited"]) == 1 for r in rows)
    print(f"{label}: mean Jaccard of cited chunks {mean(j):.2f}, identical sets {sum(x == 1 for x in j)}/{len(j)}, "
          f"Jaccard >= 0.5 {sum(x >= 0.5 for x in j)}/{len(j)}; relevant cited in both {both}/{len(j)}, in one only {one}/{len(j)}")


def compare(g, a, b):
    rel = set(g["relevant"])
    return {"id": g["id"], "a": a, "b": b, "cited_jaccard": round(jaccard(a["cited"], b["cited"]), 2),
            "relevant_cited": [bool(rel & set(a["cited"])), bool(rel & set(b["cited"]))]}


def show(r):
    print(f"  {r['id']}  J {r['cited_jaccard']:.2f}  {r['a']['status']:<9} {' '.join(r['a']['cited']) or '-'}"
          f"  |  {r['b']['status']:<9} {' '.join(r['b']['cited']) or '-'}", flush=True)


def mr2(rag, pairs, answers):
    print(f"\n== MR-2: cited chunks under paraphrase, {len(pairs)} pairs (original | paraphrase)")
    rows = []
    for g in pairs:
        answers[g["id"]] = ask(rag, g["query"])
        rows.append(compare(g, answers[g["id"]], ask(rag, g["paraphrase"])))
        show(rows[-1])
    overlap(rows, "\nMR-2")
    return rows


def mr3(rag, pairs, answers):
    print(f"\n== MR-3: cited chunks with the sources in reverse order, {len(pairs)} queries (original | reversed)")
    rows = []
    for g in pairs:
        rows.append(compare(g, answers[g["id"]], ask(rag, g["query"], reverse=True)))
        show(rows[-1])
    overlap(rows, "\nMR-3")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cfg = config.load()
    pairs = [g for g in jsonl.read(config.project_path(cfg["evaluation"]["gold_set"])) if "paraphrase" in g]
    rag = RAG(cfg)
    answers = {}
    out = {"MR-1": mr1(rag, pairs), "MR-2": mr2(rag, pairs, answers), "MR-3": mr3(rag, pairs, answers)}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
