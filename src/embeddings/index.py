import chromadb

from common import config

BATCH = 1000  # Chroma rejects batches above ~5461 records


def client(cfg):
    return chromadb.PersistentClient(path=str(config.project_path(cfg["vector_store"]["path"])))


def hnsw(cfg, **override):
    v = cfg["vector_store"]
    res = {"space": v["distance"], "ef_construction": v["ef_construction"],
           "max_neighbors": v["max_neighbors"], "ef_search": v["ef_search"]}
    res.update(override)
    return res


def create(db, name, hnsw_cfg):
    if name in [c.name for c in db.list_collections()]:
        db.delete_collection(name)
    return db.create_collection(name, configuration={"hnsw": hnsw_cfg}, embedding_function=None)


def fill(col, ids, vectors, texts, metas):
    for i in range(0, len(ids), BATCH):
        j = i + BATCH
        col.add(ids=ids[i:j], embeddings=vectors[i:j], documents=texts[i:j], metadatas=metas[i:j])


def open_collection(cfg):
    return client(cfg).get_collection(cfg["vector_store"]["collection"])
