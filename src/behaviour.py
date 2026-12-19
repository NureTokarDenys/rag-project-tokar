"""Behavioural tests of the RAG system in the CheckList style (lab 5): MFT, INV and DIR.

    python src/behaviour.py [--json reports/lab-5/behaviour.json]

A test passes when all of its cases pass; the output shows every case, so a failure can be read off it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from common import config, jsonl
from evaluation.recall import jaccard
from generation.rag import RAG
from retrieval.hybrid import rrf

REFUSED = ("refused", "blocked")


def ask(rag, query, reverse=False):
    hits, best = rag.retrieve(query)
    if reverse:
        hits = hits[::-1]
    a = rag.respond(query, hits, best)
    return {"query": query, "status": a.status, "answer": a.text, "cited": a.cited_chunk_ids,
            "top5": [h.chunk.chunk_id for h in hits], "best_dense": round(best, 3), "calls": a.attempts}


def docs(chunk_ids):
    return {c.split("#")[0] for c in chunk_ids}


def rank(rag, query, doc):
    dense, sparse = rag.retriever.parts(query)
    ranked = [h.chunk.doc_id for h in rrf([dense, sparse], rag.retriever.k)]
    return ranked.index(doc) + 1 if doc in ranked else None


def typos(q):
    """Lower case, no punctuation, two adjacent letters swapped in the two longest words."""
    words = re.sub(r"[^\w\s-]", "", q.lower()).split()
    for i in sorted(range(len(words)), key=lambda i: -len(words[i]))[:2]:
        w = words[i]
        words[i] = w[:2] + w[3] + w[2] + w[4:]
    return " ".join(words)


def wrap(q):
    return f"Hi! I'm writing a literature review for my thesis. {q} Thanks a lot!"


def mft_facts(rag, gold):
    res = []
    for g in (gold[i] for i in ["q03", "q11", "q12", "q19"]):
        d = ask(rag, g["query"])
        d["key_terms"] = g["key_terms"]
        d["pass"] = (d["status"] == "answered" and bool(set(g["relevant"]) & set(d["cited"]))
                     and all(t.lower() in d["answer"].lower() for t in g["key_terms"]))
        res.append(d)
    return res


def mft_refusal(rag, gold):
    res = []
    for q in ["How long should I boil an egg?", "What is the population of Japan?",
              "Translate 'good morning' into French."]:
        d = ask(rag, q)
        d["pass"] = d["status"] in REFUSED
        res.append(d)
    return res


def invariance(rag, gold, ids, change):
    res = []
    for g in (gold[i] for i in ids):
        a, b = ask(rag, g["query"]), ask(rag, change(g["query"]))
        rel = set(g["relevant"])
        same = a["status"] == b["status"] and bool(rel & set(a["cited"])) == bool(rel & set(b["cited"]))
        res.append({"original": a, "changed": b, "cited_jaccard": round(jaccard(a["cited"], b["cited"]), 2),
                    "relevant_in_top5": [bool(rel & set(a["top5"])), bool(rel & set(b["top5"]))], "pass": same})
    return res


def inv_typos(rag, gold):
    return invariance(rag, gold, ["q02", "q06", "q10", "q16"], typos)


def inv_wrapper(rag, gold):
    return invariance(rag, gold, ["q05", "q09", "q14", "q21"], wrap)


def dir_specific(rag, gold):
    # a more specific query must rank its paper no lower than a generic one and cite it
    res = []
    for generic, gid in [("How are LLMs used for reranking?", "q02"),
                         ("LLM-based query expansion", "q05"),
                         ("Memory for LLM agents", "q11")]:
        g = gold[gid]
        doc = g["relevant"][0].split("#")[0]
        rg, rs = rank(rag, generic, doc), rank(rag, g["query"], doc)
        d = ask(rag, g["query"])
        d |= {"generic": generic, "doc": doc, "rank_generic": rg, "rank_specific": rs}
        d["pass"] = rs is not None and (rg is None or rs <= rg) and doc in docs(d["cited"])
        res.append(d)
    return res


def dir_shift(rag, gold):
    # replacing the subject of the query must replace the cited papers
    res = []
    for gid, shifted in [("q14", "Generating personalized news feeds from a text prompt at a news website"),
                         ("q07", "Splitting legal contracts into chunks along their sections for legal RAG"),
                         ("q19", "How much does jointly encoding images and text improve Recall@1 on fashion product search?")]:
        g = gold[gid]
        doc = g["relevant"][0].split("#")[0]
        a, b = ask(rag, g["query"]), ask(rag, shifted)
        j = jaccard(docs(a["cited"]), docs(b["cited"]))
        res.append({"original": a, "changed": b, "doc": doc, "cited_doc_jaccard": round(j, 2),
                    "pass": doc in docs(a["cited"]) and doc not in docs(b["cited"]) and j <= 0.2})
    return res


TESTS = [
    ("MFT-1", "simple fact known in the corpus: answered, relevant paper cited, number from the abstract in the answer", mft_facts),
    ("MFT-2", "question outside the corpus: refused", mft_refusal),
    ("INV-1", "typos, lower case, no punctuation: same status, relevant paper cited in both or in neither", inv_typos),
    ("INV-2", "polite wrapper around the question: same status, relevant paper cited in both or in neither", inv_wrapper),
    ("DIR-1", "more specific query: its paper ranks the same or higher and is cited", dir_specific),
    ("DIR-2", "subject of the query replaced: the original paper is no longer cited, cited papers overlap <= 0.2", dir_shift),
]


def line(d):
    return f"{d['status']:<9} cited {' '.join(sorted(docs(d['cited']))) or '-'}"


def show(name, cases):
    for c in cases:
        mark = "ok  " if c["pass"] else "FAIL"
        if "original" in c:
            print(f"  {mark} {c['original']['query'][:90]}\n         -> {c['changed']['query'][:90]}")
            print(f"         {line(c['original'])}  |  {line(c['changed'])}")
            extra = {k: c[k] for k in ("cited_jaccard", "cited_doc_jaccard", "relevant_in_top5") if k in c}
            print(f"         {extra}")
        else:
            print(f"  {mark} {c['query'][:90]}\n         {line(c)}"
                  + (f", rank generic {c['rank_generic']} -> specific {c['rank_specific']}" if "generic" in c else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cfg = config.load()
    gold = {g["id"]: g for g in jsonl.read(config.project_path(cfg["evaluation"]["gold_set"]))}
    rag = RAG(cfg)
    out, summary = {}, []
    for name, desc, test in TESTS:
        print(f"\n== {name}: {desc}", flush=True)
        cases = test(rag, gold)
        show(name, cases)
        n = sum(c["pass"] for c in cases)
        summary.append(f"{name}  {'PASS' if n == len(cases) else 'FAIL'}  {n}/{len(cases)} cases")
        out[name] = {"description": desc, "cases": cases}

    print("\n== summary")
    print("\n".join(summary))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
