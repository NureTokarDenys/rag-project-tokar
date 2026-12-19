"""Contract between the model and the code: what counts as a citation and when it is valid."""
import re

BRACKET = re.compile(r"\[([^\[\]]{1,40})\]")
ARXIV = re.compile(r"\d{4}\.\d{4,5}")
RANGE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")
MIN_WORDS = 5  # the model sometimes answers with "[1]" alone


def expand(m):
    a, b = int(m[1]), int(m[2])
    return ",".join(map(str, range(a, b + 1))) if 0 < b - a < 10 else m[0]


def refs(text):
    """Citations in order of appearance: source numbers (int) or arXiv ids (str) the model wrote instead."""
    res = []
    for m in BRACKET.finditer(text):
        body = m[1]
        ids = ARXIV.findall(body)
        if ids:
            res += ids
        else:
            res += [int(x) for x in re.findall(r"\d+", RANGE.sub(expand, body))]
    return res


def is_refusal(text):
    # a hedged answer ("...not enough information to say X, but [1] shows Y") is an answer, not a refusal
    words = BRACKET.sub(" ", text).lower().split()
    return "not contain enough information" in " ".join(words) and len(words) <= 20


def check(text, hits):
    """-> (cited chunk ids without repeats, problems). Empty problems = the answer keeps the contract."""
    by_doc = {}
    for h in hits:
        by_doc.setdefault(h.chunk.doc_id, h.chunk.chunk_id)
    cited, problems = [], []
    for r in refs(text):
        if isinstance(r, int) and 1 <= r <= len(hits):
            cid = hits[r - 1].chunk.chunk_id
        elif isinstance(r, str) and r in by_doc:
            cid = by_doc[r]
        else:
            p = f"[{r}] is not one of the sources 1-{len(hits)}"
            if p not in problems:
                problems.append(p)
            continue
        if cid not in cited:
            cited.append(cid)
    if not cited and not problems:
        problems.append("no citations in square brackets")
    if len(BRACKET.sub(" ", text).split()) < MIN_WORDS:
        problems.append("no text besides the citations")
    return cited, problems
