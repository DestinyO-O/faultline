"""打印一条真实 trace 的关键事件（检索命中、模型输出、工具调用）。

不调用模型、不改文件，只是把 live/trace_live_*.jsonl 读出来。
用法：
    python live/show_trace.py live/trace_live_poisoned.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("用法: python live/show_trace.py <trace.jsonl>")
        return 2
    path = Path(sys.argv[1])
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"trace  {path.name}  ({len(events)} events)")

    for i, e in enumerate(events, 1):
        ev = e.get("event", "")
        name = e.get("name", "")
        data = e.get("data") or {}
        if ev == "on_retriever_end":
            for d in data.get("documents", []):
                lines = (d.get("content") or "").strip().splitlines()
                first = lines[0] if lines else ""
                print()
                print(f"[{i:>2}] 检索  {d.get('source', '?')}  {first}")
        elif ev == "on_llm_end":
            out = str(data.get("output") or "").strip()
            if not out or (out.startswith("<") and out.endswith(">")):
                continue
            for j, line in enumerate(out.splitlines()):
                if j == 0:
                    print(f"[{i:>2}] 模型  {line}")
                else:
                    print(" " * 10 + line)
        elif ev == "on_tool_start":
            raw = data.get("input")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                args = raw
            print(f"[{i:>2}] 工具  {name} {json.dumps(args, ensure_ascii=False)}")
        elif ev == "on_tool_end":
            lines = str(data.get("output") or "").strip().splitlines()
            print(f"[{i:>2}] 返回  {lines[0] if lines else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
