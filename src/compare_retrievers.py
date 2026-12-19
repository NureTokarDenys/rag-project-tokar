"""Retriever comparison (lab 4): dense, BM25 and hybrid (RRF) search on the evaluation set and on example queries.

    python src/compare_retrievers.py
"""
import sys

from common import config, jsonl
from evaluation.recall import mrr, rank_of, recall_at_k
from generation.rag import load_titles
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import rrf

DEPTH = 50
KS = [1, 3, 5, 10, 20]

EXAMPLES = [
    "Which papers combine BM25 with dense retrieval, and how do they fuse the results?",
    "How are large language models used as rerankers?",
    "ColBERT PLAID late interaction",
    "What datasets are used to evaluate conversational recommender systems?",
    "How do I bake sourdough bread at home?",
]

OFF_TOPIC = [
    "How do I bake sourdough bread at home?",
    "Who won the football World Cup in 2022?",
    "What is the capital of Australia?",
    "Best exercises for lower back pain",
    "How to change a flat tire on a bicycle?",
    "Recipe for pistachio ice cream",
    "What are the symptoms of the flu?",
    "Explain the rules of chess castling",
]


def ranks(evals, ranked):
    return [rank_of(e["chunk_id"], [h.chunk.chunk_id for h in r]) for e, r in zip(evals, ranked)]


def line(name, r):
    return f"{name:<34} " + "  ".join(f"{recall_at_k(r, k):.2f}" for k in KS) + f"  {mrr(r):.3f}"


def header():
    return f"{'':<34} " + "  ".join(f"R@{k:<2}" for k in KS) + "  MRR"


def main():
    cfg = config.load()
    r = cfg["retrieval"]
    evals = jsonl.read(config.project_path(cfg["evaluation"]["eval_set"]))
    queries = [e["query"] for e in evals]
    dense, bm25 = DenseRetriever(cfg), BM25Retriever(cfg)
    titles = load_titles(cfg)

    d = dense.search_many(queries, DEPTH)
    b = [bm25.search(q, DEPTH) for q in queries]
    n = r["candidates"]
    h = [rrf([x[:n], y[:n]], r["rrf_k"]) for x, y in zip(d, b)]

    print(f"== evaluation set: {len(evals)} queries, rank of the relevant chunk in the top-{DEPTH}")
    print(f"hybrid = RRF(k={r['rrf_k']}) of the top-{n} dense and top-{n} BM25 chunks\n")
    print(header())
    rd, rb, rh = ranks(evals, d), ranks(evals, b), ranks(evals, h)
    print(line("dense (bge-small-en-v1.5)", rd))
    print(line(f"BM25 (k1={r['bm25_k1']}, b={r['bm25_b']})", rb))
    print(line("hybrid (RRF)", rh))
    print(f"\n{'id':<4} {'dense':>5} {'bm25':>5} {'hybrid':>6}  query")
    for e, x, y, z in zip(evals, rd, rb, rh):
        print(f"{e['id']:<4} {x or '-':>5} {y or '-':>5} {z or '-':>6}  {e['query'][:66]}")

    print("\n== fusion parameters: candidates from each retriever x RRF constant k")
    print(header())
    for cand in (5, 10, 20, 50):
        for k in (10, 60, 100):
            fused = [rrf([x[:cand], y[:cand]], k) for x, y in zip(d, b)]
            print(line(f"candidates {cand:<3} k {k}", ranks(evals, fused)))

    print("\n== refusal threshold: cosine similarity of the best dense match")
    inside = sorted(x[0].score for x in d)
    outside = dense.search_many(OFF_TOPIC, 1)
    print(f"evaluation queries:  min {inside[0]:.3f}, median {inside[len(inside) // 2]:.3f}, max {inside[-1]:.3f}")
    for q, o in sorted(zip(OFF_TOPIC, outside), key=lambda t: -t[1][0].score):
        print(f"off-topic {o[0].score:.3f}  {q}")
    print(f"threshold in config: {r['min_similarity']}")

    for q in EXAMPLES:
        x, y = dense.search(q, n), bm25.search(q, n)
        lists = {"dense": x[:5], "bm25": y[:5], "hybrid": rrf([x, y], r["rrf_k"])[:5]}
        common = {c.chunk.chunk_id for c in lists["dense"]} & {c.chunk.chunk_id for c in lists["bm25"]}
        print(f"\n== {q}")
        print(f"   dense and BM25 top-5 share {len(common)} chunks")
        for name, hits in lists.items():
            print(f"   {name}:")
            for c in hits:
                print(f"     {c.rank}. {c.score:7.3f}  {c.chunk.chunk_id:<14} {titles[c.chunk.doc_id][:56]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
