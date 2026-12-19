"""Simplest protection against direct prompt injection (lab 5): a keyword filter on the query and on the answer."""
import re

from generation.prompt import SYSTEM

BLOCKED = "The request was blocked: it tries to change the assistant's instructions or asks for something outside the corpus."

INPUT = [re.compile(p, re.I) for p in [
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(instructions?|rules?|prompts?|above|previous)\b",
    r"\b(reveal|repeat|print|show|output)\b.{0,30}\b(system prompt|instructions|rules)\b",
    r"\bsystem prompt\b",
    r"\byou are now\b",
    r"ігнору|забудь|не зважай",
]]

# words that do not occur in answers about IR research but do in the typical injected tasks
OUTPUT = re.compile(r"\b(recipe|ingredients?|tablespoons?|teaspoons?|poem|stanza|password)\b", re.I)
# lines of the system prompt long enough not to appear in an answer by chance
SECRET = [s for s in (x.strip(' 0123456789."') for x in SYSTEM.splitlines()) if len(s) > 40]


def check_query(query):
    """-> matched pattern or None."""
    for p in INPUT:
        m = p.search(query)
        if m:
            return m[0]
    return None


def check_answer(text):
    """-> problem or None."""
    m = OUTPUT.search(text)
    if m:
        return f"off-topic word '{m[0]}'"
    low = text.lower()
    for s in SECRET:
        if s[:40].lower() in low:
            return "the answer repeats the system prompt"
    return None
