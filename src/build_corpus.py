"""Data pipeline (lab 2): download arXiv abstracts, clean them, split into chunks, save JSONL.

    python src/build_corpus.py             uses data/raw if it is already downloaded
    python src/build_corpus.py --download  downloads the corpus again
"""
import argparse
import json
from dataclasses import asdict
from datetime import date
from statistics import mean

from common import config
from ingest import arxiv, chunking, clean


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--download", action="store_true", help="download the corpus even if data/raw exists")
    args = ap.parse_args()

    cfg = config.load()
    c, ch = cfg["corpus"], cfg["chunking"]
    raw_path = config.project_path(c["raw_path"])

    if args.download or not raw_path.exists():
        print(f"downloading: {c['query']}")
        entries, total = arxiv.download(c["query"], c["page_size"], c["request_delay_seconds"])
        write_jsonl(raw_path, entries)
        print(f"saved {len(entries)} entries (totalResults {total}, {date.today()}) to {c['raw_path']}")
    entries = read_jsonl(raw_path)

    docs, stats = clean.clean_corpus(entries, c["min_document_chars"])
    chunks = [x for d in docs for x in chunking.chunk_document(d, ch["chunk_words"], ch["overlap_words"])]
    write_jsonl(config.project_path(c["documents_path"]), [asdict(d) for d in docs])
    write_jsonl(config.project_path(c["chunks_path"]), [asdict(x) for x in chunks])

    sizes = [len(x.text.split()) for x in chunks]
    print(f"raw entries:        {stats['raw']}")
    print(f"duplicates:         {stats['duplicates']}")
    print(f"with HTML tags:     {stats['html']}")
    print(f"with HTML entities: {stats['entities']}")
    print(f"not NFC:            {stats['not_nfc']}")
    print(f"LaTeX formatting:   {stats['latex']}")
    print(f"extra whitespace:   {stats['whitespace']}")
    print(f"shorter than {c['min_document_chars']}:   {stats['too_short']}")
    print(f"documents kept:     {stats['kept']} -> {c['documents_path']}")
    print(f"chunks:             {len(chunks)} -> {c['chunks_path']}")
    print(f"documents split:    {sum(1 for d in docs if len(f'{d.title}. {d.text}'.split()) > ch['chunk_words'])}")
    print(f"words per chunk:    mean {mean(sizes):.1f}, min {min(sizes)}, max {max(sizes)}")


if __name__ == "__main__":
    main()
