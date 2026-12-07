"""Deterministic hashing embedder: no model download, no API key. Swap for a real model in prod."""
import hashlib, math, re

DIM = 256

def embed(text: str) -> list[float]:
    v = [0.0] * DIM
    toks = re.findall(r"[a-z0-9]+", text.lower())
    for t in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
        h = int(hashlib.md5(t.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0 if (h >> 64) & 1 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]
