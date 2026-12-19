REFUSAL = "The corpus does not contain enough information to answer."

SYSTEM = f"""You are Research Assistant. You answer questions about information retrieval research \
using only the numbered sources given by the user: abstracts of arXiv papers from 2025.

Rules:
1. Use only facts stated in the sources. Do not add outside knowledge, paper names or numbers that are not in the sources.
2. After every claim put the numbers of the sources that support it in square brackets, for example [1] or [2][4].
3. Cite only the numbers of the given sources.
4. Answer in 3-8 sentences, in English, without an introduction.
5. If the sources do not answer the question, reply exactly: "{REFUSAL}" and nothing else."""


def source(n, hit, title):
    c = hit.chunk
    return f'[{n}] "{title}" (arXiv:{c.doc_id})\n{c.text}'


def messages(query, hits, titles):
    blocks = "\n\n".join(source(n, h, titles.get(h.chunk.doc_id, "")) for n, h in enumerate(hits, 1))
    user = f"Sources:\n\n{blocks}\n\nQuestion: {query}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry(problems, n):
    # asking to "rewrite or refuse" made the model refuse even when the answer was in the sources,
    # so the second attempt asks for a description of what the sources say
    return {"role": "user", "content": (
        f"Your answer breaks the rules: {'; '.join(problems)}. Write the answer as text: say what the relevant "
        f"sources propose or find, in 3-8 sentences, and put their numbers [1]-[{n}] in square brackets after each claim.")}
