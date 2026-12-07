from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from . import db
from .graph import graph

@asynccontextmanager
async def lifespan(_):
    db.init()
    yield

app = FastAPI(title="rag-agent-service", lifespan=lifespan)

class Q(BaseModel):
    question: str
    k: int = 3

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(q: Q):
    return graph.invoke({"question": q.question, "k": q.k})
