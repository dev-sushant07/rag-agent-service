"""LangGraph: retrieve -> generate. Every node appends a trace span (name, ms)."""
import os, time
from typing import TypedDict
from langgraph.graph import StateGraph, END
from . import db

class S(TypedDict, total=False):
    question: str
    k: int
    hits: list
    answer: str
    mode: str
    trace: list

def traced(name, fn):
    def run(s: S) -> S:
        t = time.perf_counter()
        out = fn(s)
        out["trace"] = s.get("trace", []) + [{"node": name, "ms": round((time.perf_counter() - t) * 1000, 2)}]
        return out
    return run

def retrieve(s: S) -> S:
    return {"hits": [{"id": i, "text": t, "score": round(float(sc), 4)} for i, t, sc in db.search(s["question"], s.get("k", 3))]}

def generate(s: S) -> S:
    ctx = "\n".join(h["text"] for h in s["hits"])
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"), max_tokens=400,
            messages=[{"role": "user", "content": f"Answer using only this context.\n\n{ctx}\n\nQ: {s['question']}"}])
        return {"answer": r.content[0].text, "mode": "claude"}
    return {"answer": s["hits"][0]["text"] if s["hits"] else "no context found", "mode": "extractive"}

g = StateGraph(S)
g.add_node("retrieve", traced("retrieve", retrieve))
g.add_node("generate", traced("generate", generate))
g.set_entry_point("retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
graph = g.compile()
