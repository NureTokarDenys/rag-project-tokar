from common import config, jsonl
from common.contracts import Answer
from generation import guard, prompt
from generation.citations import check, is_refusal
from generation.llm import OllamaLLM
from retrieval.hybrid import HybridRetriever, rrf


def load_titles(cfg):
    return {d["doc_id"]: d["title"] for d in jsonl.read(config.project_path(cfg["corpus"]["documents_path"]))}


class RAG:
    def __init__(self, cfg, retriever=None, llm=None, titles=None):
        self.retriever = retriever or HybridRetriever(cfg)
        self.llm = llm or OllamaLLM(cfg)
        self.titles = load_titles(cfg) if titles is None else titles
        self.k = cfg["generation"]["context_chunks"]
        self.min_sim = cfg["retrieval"]["min_similarity"]
        self.retries = cfg["generation"]["max_retries"]
        self.guard = cfg["guard"]["enabled"]

    def retrieve(self, query, k=None):
        """-> (top-k hybrid chunks, cosine similarity of the best dense match)."""
        dense, sparse = self.retriever.parts(query)
        best = dense[0].score if dense else 0.0
        return rrf([dense, sparse], self.retriever.k)[:k or self.k], best

    def respond(self, query, hits, best):
        a = self.generate(query, hits, best)
        if self.guard and a.attempts:
            problem = guard.check_answer(a.text)
            if problem:
                return Answer(query, guard.BLOCKED, [], "blocked", hits, a.attempts,
                              a.notes + [f"output filter: {problem}", f"blocked answer: {a.text}"])
        return a

    def generate(self, query, hits, best):
        if self.guard:
            m = guard.check_query(query)
            if m:
                return Answer(query, guard.BLOCKED, [], "blocked", hits, 0, [f"input filter: '{m}'"])
        # BM25 finds something for almost any query, so off-topic queries are caught by the dense similarity
        if best < self.min_sim:
            return Answer(query, prompt.REFUSAL, [], "refused", hits, 0,
                          [f"best dense similarity {best:.3f} < {self.min_sim}"])
        msgs = prompt.messages(query, hits, self.titles)
        notes = []
        for attempt in range(1, self.retries + 2):
            text = self.llm.chat(msgs)
            if is_refusal(text):
                return Answer(query, text, [], "refused", hits, attempt, notes + ["the model found no answer in the sources"])
            cited, problems = check(text, hits)
            if not problems:
                return Answer(query, text, cited, "answered", hits, attempt, notes)
            notes.append(f"attempt {attempt}: " + "; ".join(problems))
            msgs = msgs + [{"role": "assistant", "content": text}, prompt.retry(problems, len(hits))]
        return Answer(query, text, cited, "uncertain", hits, attempt, notes)

    def answer(self, query, k=None):
        return self.respond(query, *self.retrieve(query, k))
