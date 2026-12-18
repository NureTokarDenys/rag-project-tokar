"""Dense search (lab 3): the top-k chunks for a query, with ids and cosine similarity.

    python src/search.py "How are large language models used as rerankers?" [-k 5]
"""
import argparse
import sys
import time

from common import config
from retrieval.dense import DenseRetriever


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query")
    ap.add_argument("-k", type=int)
    args = ap.parse_args()

    cfg = config.load()
    k = args.k or cfg["retrieval"]["top_k"]
    r = DenseRetriever(cfg)
    t0 = time.time()
    hits = r.search(args.query, k)
    ms = (time.time() - t0) * 1000
    titles = {m["doc_id"]: m["title"] for m in r.col.get(ids=[h.chunk.chunk_id for h in hits])["metadatas"]}

    print(f"query: {args.query}")
    print(f"top-{k} of {r.col.count()} chunks, {ms:.0f} ms\n")
    for h in hits:
        print(f"{h.rank}. {h.score:.3f}  {h.chunk.chunk_id:<14} {titles[h.chunk.doc_id][:90]}")
        print(f"   {h.chunk.text[:160]}...")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
