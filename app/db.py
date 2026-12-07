import json, os, time
import psycopg
from pgvector.psycopg import register_vector
from .embed import embed, DIM

DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@db:5432/rag")

def conn():
    c = psycopg.connect(DSN, autocommit=True)
    register_vector(c)
    return c

def init(path="data/docs.jsonl"):
    for _ in range(30):
        try:
            with psycopg.connect(DSN, autocommit=True) as c:
                c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            break
        except psycopg.OperationalError:
            time.sleep(1)
    with conn() as c:
        c.execute(f"CREATE TABLE IF NOT EXISTS chunks (id text PRIMARY KEY, text text, emb vector({DIM}))")
        if c.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0:
            for line in open(path):
                d = json.loads(line)
                c.execute("INSERT INTO chunks VALUES (%s,%s,%s)", (d["id"], d["text"], embed(d["text"])))

def search(query: str, k: int = 3):
    with conn() as c:
        return c.execute(
            "SELECT id, text, 1-(emb <=> %s::vector) AS score FROM chunks ORDER BY emb <=> %s::vector LIMIT %s",
            (embed(query), embed(query), k)).fetchall()
