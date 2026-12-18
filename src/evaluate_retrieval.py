"""Retrieval evaluation (lab 3): Recall@k of dense search on the evaluation set and search parameter experiments.

    python src/evaluate_retrieval.py                 Recall@5/@10 of the index in data/index, rank of every query
    python src/evaluate_retrieval.py --experiments   + HNSW parameters, exact search, query instruction, other model
"""
import argparse
import random
import sys
import time

import chromadb
import numpy as np

from common import config, jsonl
from embeddings import index
from embeddings.encoder import Encoder
from evaluation.recall import doc_ranking, mrr, rank_of, recall_at_k
from retrieval.dense import DenseRetriever

DEPTH = 50
KS = [1, 3, 5, 10, 20]
OTHER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def ranks(evals, ranked):
    chunk = [rank_of(e["chunk_id"], r) for e, r in zip(evals, ranked)]
    doc = [rank_of(e["chunk_id"].split("#")[0], doc_ranking(r)) for e, r in zip(evals, ranked)]
    return chunk, doc


def line(name, r, ks):
    cols = "  ".join(f"{recall_at_k(r, k):.2f}" for k in ks)
    return f"{name:<44} {cols}  {mrr(r):.3f}"


def ranks_line(name, r):
    return f"{name:<44} " + " ".join(str(x or "-") for x in r)


def header(ks):
    return f"{'':<44} " + "  ".join(f"R@{k:<2}" for k in ks) + "  MRR"


def exact(vectors, ids, queries, depth):
    top = np.argsort(-(queries @ vectors.T), axis=1)[:, :depth]
    return [[ids[i] for i in row] for row in top]


def chroma_top(col, queries, k):
    res = col.query(query_embeddings=queries, n_results=k, include=[])
    return res["ids"]


def main_eval(cfg, evals, ks):
    r = DenseRetriever(cfg)
    hits = r.search_many([e["query"] for e in evals], DEPTH)
    ranked = [[h.chunk.chunk_id for h in hs] for hs in hits]
    chunk, doc = ranks(evals, ranked)

    print(f"index: {cfg['vector_store']['collection']}, {r.col.count()} chunks, model {r.encoder.name}")
    print(f"HNSW: {index.hnsw(cfg)}\n")
    print(f"{'id':<4} {'chunk':>5} {'doc':>4}  {'score':>5}  query")
    for e, c, d, hs in zip(evals, chunk, doc, hits):
        score = next((h.score for h in hs if h.chunk.chunk_id == e["chunk_id"]), None)
        print(f"{e['id']:<4} {c or '-':>5} {d or '-':>4}  {f'{score:.3f}' if score else '  -  ':>5}  {e['query'][:80]}")
    print(f"\n(rank of the relevant chunk / of its document in the top-{DEPTH}, '-' = not found)\n")
    print(header(ks))
    print(line("chunk level", chunk, ks))
    print(line("document level", doc, ks))
    return r


def experiments(cfg, evals, r):
    queries = [e["query"] for e in evals]
    data = r.col.get(include=["embeddings", "documents", "metadatas"])
    ids, vectors = data["ids"], np.asarray(data["embeddings"], dtype=np.float32)
    qv = r.encoder.queries(queries)

    print("\n== exact search vs HNSW (bge-small, query instruction)")
    print(header(KS))
    exact_ranks = ranks(evals, exact(vectors, ids, qv, DEPTH))[0]
    hnsw_ranks = ranks(evals, chroma_top(r.col, qv, DEPTH))[0]
    print(line("exact (brute force, numpy)", exact_ranks, KS))
    print(line("HNSW as configured", hnsw_ranks, KS))

    # ANN quality needs more queries than 22: titles of random documents, compared with the exact top-10
    docs = jsonl.read(config.project_path(cfg["corpus"]["documents_path"]))
    probe = r.encoder.queries([d["title"] for d in random.Random(3).sample(docs, 300)])
    truth = exact(vectors, ids, probe, 10)

    print("\n== HNSW parameters (top-10 queries; ANN recall = share of the exact top-10 found)")
    print(f"{'M':>3} {'ef_c':>5} {'ef_s':>5}   R@5   R@10   ANN@10   ms/query   build s")
    db = chromadb.EphemeralClient()
    for m in [4, 8, 16, 32]:
        for efc in [100, 200]:
            # ef_search is set at creation: modify() did not change the index that was already loaded
            for efs in [10, 50, 100, 200]:
                t0 = time.time()
                h = index.hnsw(cfg, max_neighbors=m, ef_construction=efc, ef_search=efs)
                col = index.create(db, f"m{m}-c{efc}-s{efs}", h)
                index.fill(col, ids, vectors, data["documents"], data["metadatas"])
                build = time.time() - t0
                ch = ranks(evals, chroma_top(col, qv, 10))[0]
                t0 = time.time()
                found = chroma_top(col, probe, 10)
                ms = (time.time() - t0) * 1000 / len(probe)
                ann = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
                print(f"{m:>3} {efc:>5} {efs:>5}   {recall_at_k(ch, 5):.2f}  {recall_at_k(ch, 10):.2f}"
                      f"    {ann:.3f}     {ms:6.2f}     {build:5.1f}")
                db.delete_collection(col.name)

    # HNSW is built with parallel inserts, so two builds with the same parameters give slightly different graphs
    deep = exact(vectors, ids, qv, DEPTH)
    print(f"\n== stability over 3 builds (M 16, ef_c 200; ANN@{DEPTH} on the evaluation set)")
    for efs in [100, 200]:
        for run in range(3):
            h = index.hnsw(cfg, max_neighbors=16, ef_construction=200, ef_search=efs)
            col = index.create(db, f"s{efs}-{run}", h)
            index.fill(col, ids, vectors, data["documents"], data["metadatas"])
            found = chroma_top(col, qv, DEPTH)
            ann = np.mean([len(set(a) & set(b)) / DEPTH for a, b in zip(found, deep)])
            ch = ranks(evals, found)[0]
            print(f"ef_search {efs:>3}, build {run + 1}: ANN@{DEPTH} {ann:.3f}, R@20 {recall_at_k(ch, 20):.2f}, "
                  f"not found: {[e['id'] for e, x in zip(evals, ch) if not x]}")
            db.delete_collection(col.name)

    print("\n== query instruction and model (exact search)")
    print(header(KS))
    instr = r.encoder.instruction
    r.encoder.instruction = ""
    plain_ranks = ranks(evals, exact(vectors, ids, r.encoder.queries(queries), DEPTH))[0]
    r.encoder.instruction = instr
    print(line("bge-small, no query instruction", plain_ranks, KS))

    other = Encoder(cfg, model=OTHER_MODEL)
    texts = data["documents"]
    lengths = [len(other.model.tokenizer(t)["input_ids"]) for t in texts]
    t0 = time.time()
    ov = other.passages(texts)
    t_enc = time.time() - t0
    other_ranks = ranks(evals, exact(ov, ids, other.queries(queries), DEPTH))[0]
    print(line(OTHER_MODEL.split("/")[1], other_ranks, KS))
    cut = sum(1 for n in lengths if n > other.model.max_seq_length)
    print(f"\n{OTHER_MODEL}: dim {other.dim}, max {other.model.max_seq_length} tokens, "
          f"{cut} of {len(texts)} chunks truncated, encoding {t_enc:.0f} s")

    print(f"\n== rank of the relevant chunk per query (q01..q{len(evals):02d}, top-{DEPTH})")
    print(ranks_line("bge-small, exact", exact_ranks))
    print(ranks_line("bge-small, HNSW as configured", hnsw_ranks))
    print(ranks_line("bge-small, no query instruction", plain_ranks))
    print(ranks_line(OTHER_MODEL.split("/")[1], other_ranks))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiments", action="store_true")
    args = ap.parse_args()

    cfg = config.load()
    evals = jsonl.read(config.project_path(cfg["evaluation"]["eval_set"]))
    print(f"evaluation set: {cfg['evaluation']['eval_set']}, {len(evals)} queries\n")
    r = main_eval(cfg, evals, cfg["evaluation"]["ks"])
    if args.experiments:
        experiments(cfg, evals, r)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
