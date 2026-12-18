"""Vector index (lab 3): encode every chunk with the embedding model and store it in Chroma with its metadata.

    python src/build_index.py
"""
import shutil
import time

from common import config, jsonl
from embeddings import index
from embeddings.encoder import Encoder


def dir_size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main():
    cfg = config.load()
    c, v = cfg["corpus"], cfg["vector_store"]
    docs = {d["doc_id"]: d for d in jsonl.read(config.project_path(c["documents_path"]))}
    chunks = jsonl.read(config.project_path(c["chunks_path"]))
    texts = [x["text"] for x in chunks]
    metas = []
    for x in chunks:
        d = docs[x["doc_id"]]
        metas.append({"doc_id": x["doc_id"], "position": x["position"], "title": d["title"],
                      "published": d["published"], "categories": d["categories"], "url": d["url"]})

    enc = Encoder(cfg)
    t0 = time.time()
    vectors = enc.passages(texts, progress=True)
    t_enc = time.time() - t0

    t0 = time.time()
    path = config.project_path(v["path"])
    # delete_collection keeps old HNSW files and sqlite pages, so the index starts from an empty folder
    shutil.rmtree(path, ignore_errors=True)
    db = index.client(cfg)
    col = index.create(db, v["collection"], index.hnsw(cfg))
    index.fill(col, [x["chunk_id"] for x in chunks], vectors, texts, metas)
    t_idx = time.time() - t0

    raw = vectors.nbytes
    print(f"model:          {enc.name} (max {enc.model.max_seq_length} tokens)")
    print(f"vectors:        {col.count()} x {enc.dim}, float32, normalized: {cfg['embeddings']['normalize']}")
    print(f"encoding:       {t_enc:.0f} s on {cfg['embeddings']['device']} ({len(chunks) / t_enc:.1f} chunks/s)")
    print(f"indexing:       {t_idx:.1f} s, HNSW {index.hnsw(cfg)}")
    print(f"vectors only:   {raw / 2**20:.1f} MB")
    print(f"index on disk:  {dir_size(path) / 2**20:.1f} MB in {v['path']}")
    print(f"collection:     {v['collection']}, metadata: {', '.join(metas[0])}")


if __name__ == "__main__":
    main()
