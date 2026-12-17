"""Corpus statistics for the data card (lab 2): sizes, chunk lengths, top words, random sample for manual review.

    python src/corpus_stats.py [--sample 10] [--seed 2]
"""
import argparse
import json
import random
import re
from collections import Counter
from statistics import mean, median

from common import config

# common English function words; without them the top-20 is just "the, of, and, ..."
STOPWORDS = set("""
a an and are as at be been but by can could do does for from has have how however in into is it its it's
may more most not of on or our over such than that the their them then there these they this those through
to under using via was we were what when where whether which while who will with within without both also
each other only all any between new two one based paper propose proposed show results approach approaches
""".split())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()

    cfg = config.load()
    c = cfg["corpus"]
    raw = read_jsonl(config.project_path(c["raw_path"]))
    docs = read_jsonl(config.project_path(c["documents_path"]))
    chunks = read_jsonl(config.project_path(c["chunks_path"]))

    raw_chars = sum(len(r["title"]) + len(r["summary"]) for r in raw)
    doc_words = [len(f"{d['title']}. {d['text']}".split()) for d in docs]
    chunk_words = [len(x["text"].split()) for x in chunks]
    per_doc = Counter(x["doc_id"] for x in chunks)

    print("== size")
    print(f"raw:     {len(raw)} entries, {raw_chars:,} characters")
    print(f"cleaned: {len(docs)} documents, {sum(len(d['title']) + len(d['text']) for d in docs):,} characters, "
          f"{sum(doc_words):,} words")
    print(f"words per document: mean {mean(doc_words):.1f}, median {median(doc_words)}, "
          f"min {min(doc_words)}, max {max(doc_words)}")
    print(f"chunks: {len(chunks)}, words per chunk: mean {mean(chunk_words):.1f}, median {median(chunk_words)}, "
          f"min {min(chunk_words)}, max {max(chunk_words)}")
    print(f"chunks per document: {dict(sorted(Counter(per_doc.values()).items()))}")
    tail = [len(x["text"].split()) for x in chunks if x["position"] > 0]
    print(f"second chunks: mean {mean(tail):.1f} words, {sum(n < 50 for n in tail)} shorter than 50")

    # chunk length in tokens of the embedding model: everything above max_seq_length would be cut off in lab 3
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["embeddings"]["model"])
    tokens = [len(t) for t in tok([x["text"] for x in chunks])["input_ids"]]
    print(f"tokens per chunk ({cfg['embeddings']['model']}): mean {mean(tokens):.1f}, median {median(tokens)}, "
          f"max {max(tokens)}, over 512: {sum(n > 512 for n in tokens)}")
    full = [n for n, w in zip(tokens, chunk_words) if w == cfg["chunking"]["chunk_words"]]
    print(f"tokens per full chunk ({len(full)} chunks): mean {mean(full):.1f}, min {min(full)}, max {max(full)}")

    primary = Counter(r["primary_category"] for r in raw)
    months = Counter(d["published"][:7] for d in docs)
    print(f"\n== primary category (top 5): {primary.most_common(5)}")
    print(f"== documents per month: {dict(sorted(months.items()))}")
    with_latex = sum(1 for d in docs if "$" in d["text"] or "\\" in d["text"])
    print(f"== documents with LaTeX ($ or \\): {with_latex}")

    words = Counter(w for d in docs for w in re.findall(r"[a-z][a-z0-9'-]*", f"{d['title']} {d['text']}".lower())
                    if w not in STOPWORDS)
    print("\n== top-20 words (without stopwords)")
    for i, (w, n) in enumerate(words.most_common(20), 1):
        print(f"{i:2}. {w:<16}{n}")

    print(f"\n== random sample of {args.sample} documents (seed {args.seed})")
    for d in random.Random(args.seed).sample(docs, args.sample):
        print(f"\n[{d['doc_id']}] {d['title']}")
        print(f"   {d['published']}, {', '.join(d['categories'])}, {len(d['text'])} chars")
        print(f"   {d['text'][:300]}{'...' if len(d['text']) > 300 else ''}")


if __name__ == "__main__":
    main()
