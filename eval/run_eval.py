#!/usr/bin/env python3
"""Run the task-level eval against one model served by oMLX. Writes JSONL + a summary."""
import json, sys, time, urllib.request, os
sys.path.insert(0, "/tmp/qwenexp")
from evaltasks import all_tasks, score

PORT = os.environ.get("EVAL_PORT", "8083")
KEY  = os.environ.get("EVAL_KEY", "sk-eval-1234")
MODEL = sys.argv[1]
TAG   = sys.argv[2] if len(sys.argv) > 2 else MODEL.replace("/", "_")
ONLY  = sys.argv[3] if len(sys.argv) > 3 else None   # optional comma list of task ids
MAXTOK = int(os.environ.get("EVAL_MAXTOK", "300"))

OUT = f"/tmp/qwenexp/results-{TAG}.jsonl"


def ask(model, prompt):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": MAXTOK, "temperature": 0.0, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return content.strip(), reasoning, dt, (d.get("usage") or {})


tasks = all_tasks()
if ONLY:
    keep = set(ONLY.split(","))
    tasks = [t for t in tasks if t["id"] in keep]

print(f"model={MODEL}  tasks={len(tasks)}  port={PORT}", flush=True)
tot = cor = parsed_n = 0
rows = []
for t in tasks:
    try:
        content, reasoning, dt, usage = ask(MODEL, t["prompt"])
        s = score(t, content)
    except Exception as e:
        content, reasoning, dt, usage, s = "", "", 0.0, {}, {"parsed": False, "correct": False, "detail": f"ERROR {e}"}
    tot += 1
    cor += bool(s["correct"]); parsed_n += bool(s["parsed"])
    row = {"task": t["id"], "kind": t["kind"], **s, "secs": round(dt, 1),
           "out_tok": (usage or {}).get("completion_tokens"),
           "raw": content[:400]}
    rows.append(row)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    flag = "PASS" if s["correct"] else "FAIL"
    print(f"  {t['id']} {flag:4s} {dt:6.1f}s  {s['detail'][:60]}", flush=True)

summary = {"model": MODEL, "tag": TAG, "tasks": tot, "parsed": parsed_n, "correct": cor,
           "accuracy": round(cor / tot, 3) if tot else 0.0,
           "tool_acc": round(sum(r["correct"] for r in rows if r["kind"] == "tool") /
                             max(1, sum(1 for r in rows if r["kind"] == "tool")), 3),
           "answer_acc": round(sum(r["correct"] for r in rows if r["kind"] == "answer") /
                               max(1, sum(1 for r in rows if r["kind"] == "answer")), 3),
           "mean_secs": round(sum(r["secs"] for r in rows) / max(1, len(rows)), 1)}
json.dump(summary, open(f"/tmp/qwenexp/summary-{TAG}.json", "w"), indent=2)
print("\n" + json.dumps(summary), flush=True)
