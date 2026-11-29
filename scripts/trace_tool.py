#!/usr/bin/env python3
"""D2: print the exact context and prompt behind one answer.

    python scripts/trace_tool.py <trace_id> [--dir traces]
"""
import argparse, json, sys
from pathlib import Path


def find(trace_id: str, folder: Path) -> dict | None:
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip() and trace_id in line[:80]:
                rec = json.loads(line)
                if rec.get("trace_id", "").startswith(trace_id):
                    return rec
    return None


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("trace_id"); ap.add_argument("--dir", default="traces", type=Path)
    a = ap.parse_args()
    rec = find(a.trace_id, a.dir)
    if not rec:
        print("trace not found", file=sys.stderr); return 1
    print(f"trace {rec['trace_id']}  {rec['timestamp']}  cache={rec['cache']}  decision={rec['decision']}")
    print(f"collection={rec['collection']} index={rec.get('index_id')} embedding={rec.get('embedding')}")
    print(f"filters={rec.get('filters')}  guardrails={rec['guardrails']}\n\nQUERY: {rec['user_query']}\n\nRETRIEVED:")
    for r in rec["retrieved"]:
        print(f"  {r['score']:.4f} {r['chunk_id']} doc={r['doc_id']} v={r['doc_version']} p{r['page']} {r['section']}")
    p = rec.get("prompt")
    print("\nPROMPT (sha256 %s):" % (p or {}).get("sha256"))
    for m in (p or {}).get("messages", []) or [{"role": "-", "content": "(no prompt: model was not called)"}]:
        print(f"--- {m['role']} ---\n{m['content']}")
    print(f"\nRESPONSE: {rec['response']}\nCITATIONS: {rec['citations']}\nLATENCY_MS: {rec['latency_ms']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
