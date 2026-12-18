from common.contracts import Chunk, RetrievedChunk
from embeddings import index
from embeddings.encoder import Encoder


class DenseRetriever:
    def __init__(self, cfg, encoder=None, collection=None):
        self.encoder = encoder or Encoder(cfg)
        self.col = collection or index.open_collection(cfg)

    def search(self, query, k):
        return self.search_many([query], k)[0]

    def search_many(self, queries, k):
        res = self.col.query(query_embeddings=self.encoder.queries(queries), n_results=k,
                             include=["documents", "metadatas", "distances"])
        out = []
        for ids, texts, metas, dists in zip(res["ids"], res["documents"], res["metadatas"], res["distances"]):
            # Chroma returns cosine distance; 1 - distance is the cosine similarity
            out.append([RetrievedChunk(Chunk(i, m["doc_id"], m["position"], t), 1 - d, r)
                        for r, (i, t, m, d) in enumerate(zip(ids, texts, metas, dists), 1)])
        return out
