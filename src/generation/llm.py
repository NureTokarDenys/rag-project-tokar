import ollama


class OllamaLLM:
    def __init__(self, cfg):
        g = cfg["generation"]
        self.client = ollama.Client(host=g["host"])
        self.model = g["model"]
        self.options = {k: g[k] for k in ("temperature", "num_predict", "num_ctx", "seed")}
        self.calls = []

    def chat(self, messages):
        r = self.client.chat(model=self.model, messages=messages, options=self.options)
        self.calls.append({"prompt_tokens": r.prompt_eval_count, "answer_tokens": r.eval_count,
                           "seconds": round(r.total_duration / 1e9, 1)})
        return r.message.content.strip()
