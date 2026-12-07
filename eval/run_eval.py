"""hit@k against the running service. Fails (exit 1) if hit@3 < 0.8."""
import json, sys, httpx
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
gold = json.load(open("eval/golden.json"))
h1 = h3 = 0
lat = []
for g in gold:
    r = httpx.post(f"{URL}/ask", json={"question": g["q"], "k": 3}, timeout=30).json()
    ids = [h["id"] for h in r["hits"]]
    h1 += ids[:1] == [g["gold"]]
    h3 += g["gold"] in ids
    lat.append(sum(t["ms"] for t in r["trace"]))
n = len(gold)
print(f"n={n} hit@1={h1/n:.2f} hit@3={h3/n:.2f} mean_trace_ms={sum(lat)/n:.1f}")
sys.exit(0 if h3 / n >= 0.8 else 1)
