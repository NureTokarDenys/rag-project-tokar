"""Research Assistant (lab 4): answers a question from the corpus and cites the retrieved abstracts.

    python src/ask.py "How are large language models used as rerankers?" [-k 5] [--json answer.json]
    python src/ask.py --batch tests/eval-set.jsonl [--json answers.json]   one line per query + summary
"""
import argparse
import json
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

from common import config, jsonl
from generation.rag import RAG


def run(rag, query, k=None):
    t0 = time.time()
    hits, best = rag.retrieve(query, k)
    t1 = time.time()
    calls = len(rag.llm.calls)
    a = rag.respond(query, hits, best)
    t2 = time.time()
    sources = [{"n": h.rank, "chunk_id": h.chunk.chunk_id, "title": rag.titles.get(h.chunk.doc_id, ""),
                "url": f"https://arxiv.org/abs/{h.chunk.doc_id}", "rrf_score": round(h.score, 5),
                "cited": h.chunk.chunk_id in a.cited_chunk_ids} for h in a.retrieved]
    return {"query": a.query, "status": a.status, "answer": a.text, "cited_chunk_ids": a.cited_chunk_ids,
            "sources": sources, "model_calls": a.attempts, "notes": a.notes,
            "best_dense_similarity": round(best, 3),
            "seconds": {"retrieval": round(t1 - t0, 2), "generation": round(t2 - t1, 2)},
            "model_calls_stats": rag.llm.calls[calls:]}


def show(d):
    s = d["seconds"]
    print(f"query: {d['query']}")
    print(f"status: {d['status']}, model calls: {d['model_calls']}, "
          f"retrieval {s['retrieval']:.1f} s, generation {s['generation']:.1f} s\n")
    for p in d["answer"].split("\n"):
        print(textwrap.fill(p, 100) if p.strip() else "")
    print("\nsources (* = cited):")
    for x in d["sources"]:
        mark = "*" if x["cited"] else " "
        print(f" {mark}[{x['n']}] {x['chunk_id']:<14} {x['url']}\n      {x['title'][:85]}")
    for n in d["notes"]:
        print(f"note: {n}")


def batch(rag, path, k):
    res = []
    for r in jsonl.read(path):
        d = run(rag, r["query"], k)
        if "chunk_id" in r:
            d["relevant_chunk_id"] = r["chunk_id"]
            d["relevant_cited"] = r["chunk_id"] in d["cited_chunk_ids"]
        cited = " ".join(f"[{x['n']}]" for x in d["sources"] if x["cited"])
        mark = {True: "relevant cited", False: "relevant not cited"}.get(d.get("relevant_cited"), "")
        print(f"{r.get('id', ''):<4} {d['status']:<9} calls {d['model_calls']}  {d['seconds']['generation']:5.1f} s  "
              f"{cited:<20} {mark}")
        res.append(d)

    print(f"\nqueries: {len(res)}, " + ", ".join(f"{s}: {n}" for s, n in Counter(d["status"] for d in res).items()))
    print(f"answers that needed a second model call: {sum(d['model_calls'] > 1 for d in res)}")
    marked = [d for d in res if "relevant_cited" in d]
    if marked:
        print(f"relevant chunk in the prompt: {sum(d['relevant_chunk_id'] in [x['chunk_id'] for x in d['sources']] for d in marked)}"
              f"/{len(marked)}, cited: {sum(d['relevant_cited'] for d in marked)}/{len(marked)}")
    gen = sorted(d["seconds"]["generation"] for d in res if d["model_calls"])
    if gen:
        print(f"generation time: median {gen[len(gen) // 2]:.1f} s, max {gen[-1]:.1f} s")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, help="chunks in the prompt (default: generation.context_chunks)")
    ap.add_argument("--batch", type=Path, help="JSONL file with a 'query' field (and optionally 'id', 'chunk_id')")
    ap.add_argument("--json", type=Path, help="also save the answer(s) to this file")
    args = ap.parse_args()
    if not args.query and not args.batch:
        ap.error("give a query or --batch")

    rag = RAG(config.load())
    if args.batch:
        out = batch(rag, args.batch, args.k)
    else:
        out = run(rag, args.query, args.k)
        show(out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
