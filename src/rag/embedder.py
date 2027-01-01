"""A free, offline, deterministic TF-IDF embedder using feature hashing."""
import hashlib
import math
import re
from collections import Counter

STOPWORDS = frozenset(
    "a an and are as at be before by can do does for from how i if in is it its "
    "may must of on or should that the their them there they this to was what "
    "when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without stopwords, with a plural 's' removed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    kept = [w for w in words if w not in STOPWORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in kept]


class TfidfEmbedder:
    def __init__(self, corpus: list[str], dims: int = 4096):
        self.dims = dims
        self.total = len(corpus)
        self.doc_freq = Counter(t for text in corpus for t in set(tokenize(text)))

    def __call__(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for token, count in Counter(tokenize(text)).items():
            idf = math.log((1 + self.total) / (1 + self.doc_freq[token])) + 1
            slot = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims
            vector[slot] += (1 + math.log(count)) * idf
        return vector
