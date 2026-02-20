import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def chunk_text(text: str, max_tokens: int = 120, overlap: int = 20) -> list[str]:
    tokens = tokenize(text)
    chunks: list[str] = []
    i = 0
    step = max(1, max_tokens - overlap)
    while i < len(tokens):
        part = tokens[i : i + max_tokens]
        if not part:
            break
        chunks.append(" ".join(part))
        i += step
    return chunks


def cosine_similarity(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def top_k(query: str, chunks: list[str], k: int = 3) -> list[str]:
    q = Counter(tokenize(query))
    ranked = sorted(chunks, key=lambda c: cosine_similarity(q, Counter(tokenize(c))), reverse=True)
    return ranked[:k]