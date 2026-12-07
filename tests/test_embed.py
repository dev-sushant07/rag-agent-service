from app.embed import embed, DIM

def dot(a, b): return sum(x * y for x, y in zip(a, b))

def test_unit_norm_and_dim():
    v = embed("hello world")
    assert len(v) == DIM and abs(dot(v, v) - 1) < 1e-6

def test_similar_closer_than_unrelated():
    q = embed("token bucket rate limiter")
    assert dot(q, embed("token bucket refills at a fixed rate")) > dot(q, embed("kafka consumer partitions"))
