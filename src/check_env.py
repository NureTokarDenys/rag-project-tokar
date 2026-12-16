"""Stack check (lab 1): every component of the chosen stack is started once on a tiny example.

    python src/check_env.py            all checks
    python src/check_env.py --offline  without the arXiv API check

1. config      config/settings.toml is readable
2. corpus      the arXiv API answers and reports the size of the configured corpus
3. embeddings  the embedding model loads and ranks a relevant passage above unrelated ones
4. vector db   Chroma stores the vectors with metadata and returns the nearest one
5. generation  Ollama answers with the configured model, using the retrieved passage as context
"""
import argparse
import re
import sys
import time
import urllib.parse
import urllib.request

from common import config

# Three toy passages (not from the corpus) - enough to see that the components fit together.
PASSAGES = [
    ("toy-1", "BM25 ranks documents by term frequency and inverse document frequency; it is a strong lexical "
              "baseline for keyword queries."),
    ("toy-2", "Dense retrievers encode queries and passages with a neural encoder and search by vector "
              "similarity; they handle paraphrased queries better than lexical methods."),
    ("toy-3", "The recipe needs two cups of flour, one egg and a pinch of salt; bake for twenty minutes."),
]
QUERY = "Which retrieval method copes with paraphrased questions?"
EXPECTED = "toy-2"


def step(title):
    print(f"\n== {title}")
    return time.time()


def done(t0, ok, msg=""):
    print(f"   {'OK  ' if ok else 'FAIL'} ({time.time() - t0:.1f} s) {msg}")
    return ok


def check_corpus(cfg):
    t0 = step("2. corpus: arXiv API")
    c = cfg["corpus"]
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": c["query"], "max_results": 1})
    try:
        xml = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
    except Exception as e:  # noqa: BLE001
        return done(t0, False, f"arXiv API not reachable: {e}")
    total = re.search(r"totalResults[^>]*>(\d+)<", xml)
    title = re.search(r"<entry>.*?<title>(.*?)</title>", xml, re.S)
    print(f"   query: {c['query']}")
    print(f"   documents: {total.group(1) if total else '?'} (expected about {c['expected_documents']})")
    if title:
        print(f"   example title: {' '.join(title.group(1).split())[:100]}")
    n = int(total.group(1)) if total else 0
    return done(t0, 500 <= n <= 10000, "corpus size within 500-10000" if 500 <= n <= 10000 else "size out of range")


def check_embeddings(cfg):
    t0 = step("3. embeddings: sentence-transformers")
    from sentence_transformers import SentenceTransformer
    e = cfg["embeddings"]
    model = SentenceTransformer(e["model"], device="cpu")
    docs = model.encode([p for _, p in PASSAGES], normalize_embeddings=e["normalize"])
    query = model.encode([e["query_instruction"] + QUERY], normalize_embeddings=e["normalize"])[0]
    sims = docs @ query
    print(f"   model: {e['model']}, dimension: {docs.shape[1]}, max tokens: {model.max_seq_length}")
    for (pid, _), s in sorted(zip(PASSAGES, sims), key=lambda x: -x[1]):
        print(f"   cos({pid}, query) = {s:.3f}")
    best = PASSAGES[int(sims.argmax())][0]
    return done(t0, best == EXPECTED, f"best passage: {best}"), docs, query


def check_vector_store(cfg, docs, query):
    t0 = step("4. vector store: Chroma")
    import chromadb
    v = cfg["vector_store"]
    client = chromadb.EphemeralClient()          # in memory: the real index is built in lab 3
    col = client.create_collection("check_env", metadata={"hnsw:space": v["distance"]})
    col.add(ids=[pid for pid, _ in PASSAGES], embeddings=docs.tolist(), documents=[p for _, p in PASSAGES],
            metadatas=[{"doc_id": pid, "position": 0} for pid, _ in PASSAGES])
    res = col.query(query_embeddings=[query.tolist()], n_results=2)
    print(f"   chromadb {chromadb.__version__}, vectors stored: {col.count()}, distance: {v['distance']}")
    for pid, dist in zip(res["ids"][0], res["distances"][0]):
        print(f"   hit {pid}: distance {dist:.3f}")
    top = res["ids"][0][0]
    return done(t0, top == EXPECTED, f"nearest: {top}"), res["documents"][0][0]


def check_generation(cfg, context):
    t0 = step("5. generation: Ollama")
    import ollama
    g = cfg["generation"]
    client = ollama.Client(host=g["host"])
    names = [m.model for m in client.list().models]
    if g["model"] not in names:
        return done(t0, False, f"model {g['model']} not pulled; available: {names}")
    prompt = (f"Answer the question using only the source below and cite it as [1].\n\n[1] {context}\n\n"
              f"Question: {QUERY}\nAnswer in one sentence.")
    r = client.generate(model=g["model"], prompt=prompt,
                        options={"temperature": g["temperature"], "num_predict": 100})
    text = " ".join(r.response.split())
    print(f"   model: {g['model']}")
    print(f"   answer: {text}")
    return done(t0, "[1]" in text, "answer cites [1]" if "[1]" in text else "no citation in the answer")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="skip the arXiv API check")
    args = ap.parse_args()

    t0 = step("1. config")
    cfg = config.load()
    print(f"   project: {cfg['project']['name']}, python {sys.version.split()[0]}")
    results = [done(t0, sys.version_info >= (3, 10), str(config.CONFIG_PATH.relative_to(config.ROOT)))]
    if not args.offline:
        results.append(check_corpus(cfg))
    ok, docs, query = check_embeddings(cfg)
    results.append(ok)
    ok, context = check_vector_store(cfg, docs, query)
    results.append(ok)
    results.append(check_generation(cfg, context))
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
