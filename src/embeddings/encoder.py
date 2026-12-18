from sentence_transformers import SentenceTransformer


class Encoder:
    def __init__(self, cfg, model=None):
        e = cfg["embeddings"]
        self.name = model or e["model"]
        self.model = SentenceTransformer(self.name, device=e.get("device", "cpu"))
        # bge models are trained with an instruction in front of short queries, passages go as is.
        self.instruction = e["query_instruction"] if self.name == e["model"] else ""
        self.batch = e["batch_size"]
        self.normalize = e["normalize"]

    @property
    def dim(self):
        return self.model.get_embedding_dimension()

    def passages(self, texts, progress=False):
        return self.model.encode(texts, batch_size=self.batch, normalize_embeddings=self.normalize,
                                 show_progress_bar=progress)

    def queries(self, texts):
        return self.model.encode([self.instruction + t for t in texts], batch_size=self.batch,
                                 normalize_embeddings=self.normalize)
