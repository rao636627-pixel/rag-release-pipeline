"""Chunking, similarity, retrieval, prompting and answering."""
import math
from collections.abc import Callable
from dataclasses import dataclass

NO_ANSWER = "I don't know"

Embed = Callable[[str], list[float]]
LLM = Callable[[str], str]


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    vector: list[float]


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of `size` characters sharing `overlap` characters."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        # Stop here, or the next chunk would lie wholly inside this one.
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 if either vector is all zeros."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return dot / (norm_a * norm_b)


def retrieve(query: str, index: list[Chunk], embed: Embed,
             k: int = 3, min_score: float = 0.3) -> list[Hit]:
    """Return at most k chunks scoring min_score or higher, best first."""
    if k <= 0:
        return []
    vector = embed(query)
    hits = [Hit(c.text, c.source, cosine(vector, c.vector)) for c in index]
    hits = [h for h in hits if h.score >= min_score]
    # sorted() is stable, so ties keep document order.
    return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


def build_prompt(question: str, hits: list[Hit]) -> str:
    """Build a grounded prompt from the question and retrieved chunks."""
    context = "\n\n".join(f"[Source: {h.source}]\n{h.text}" for h in hits)
    return (
        "Answer in one full sentence using only the chunks below. "
        f"If no chunk covers the question, reply \"{NO_ANSWER}\".\n\n"
        f"{context}\n\nQuestion: {question}\nAnswer:"
    )


def answer(question: str, index: list[Chunk], embed: Embed, llm: LLM,
           k: int = 3, min_score: float = 0.3) -> Answer:
    """Answer from retrieved chunks, without calling the model if none match."""
    hits = retrieve(question, index, embed, k, min_score)
    if not hits:
        return Answer(NO_ANSWER, [])
    reply = llm(build_prompt(question, hits))
    return Answer(reply, list(dict.fromkeys(h.source for h in hits)))
