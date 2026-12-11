#!/usr/bin/env python3
"""Run the task-level eval against one model served by an OpenAI-compatible
server (oMLX / mlx_lm.server). Writes JSONL + a summary.

Reply handling — the first version of this file measured a harness failure:

  * the budget defaults to 2048 tokens (EVAL_MAXTOK overrides). 300 tokens is
    consumed entirely by the thinking channel on a reasoning model, content
    comes back empty and every task recorded parsed=false / correct=false.
  * the scored text is content when present, otherwise the reasoning channel.
  * finish_reason is recorded per row and counted per run: a run that stopped on
    the budget is reported as `truncated`, so 0/24 can never be read as model
    quality. A truncated reply with nothing usable is retried once at
    EVAL_RETRY_MULT times the budget before it is scored.

Usage: python3 eval/run_eval.py <model> [tag] [comma,separated,task,ids]
Env:   EVAL_PORT, EVAL_KEY, EVAL_MAXTOK, EVAL_RETRY_MULT, EVAL_OUT_DIR
"""
import json, os, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaltasks import all_tasks, score  # noqa: E402

DEFAULT_MAXTOK = 2048
DEFAULT_RETRY_MULT = 2


def pick_text(content, reasoning):
    """Text to score and which channel it came from.

    content wins; the reasoning channel is the fallback for models that put the
    whole reply (thinking included) there and leave content empty.
    """
    c = (content or "").strip()
    if c:
        return c, "content"
    r = (reasoning or "").strip()
    if r:
        return r, "reasoning"
    return "", None


def needs_retry(content, reasoning, finish_reason):
    """True when the server stopped on the token budget before producing an answer.

    Any reasoning text present in that case was cut off mid-thought, so it is not
    an answer: retry at a bigger budget instead of scoring a truncated monologue.
    """
    return finish_reason == "length" and not (content or "").strip()


def ask(model, prompt, max_tokens, port, key):
    """One chat completion. Returns the fields the scorer and summary need."""
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.0,
                       "stream": False}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    secs = time.perf_counter() - t0
    choice = (d.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {"content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": d.get("usage") or {},
            "secs": secs}


def summarise(rows, model, tag, max_tok):
    """Roll-up for a run, derived entirely from the rows.

    Pure so the test and main() cannot disagree: every counter here is a
    function of the row dicts main() writes, not of a parallel accumulator.
    """
    n = len(rows)

    def acc(kind):
        sub = [r for r in rows if r["kind"] == kind]
        return round(sum(bool(r["correct"]) for r in sub) / max(1, len(sub)), 3)

    correct = sum(bool(r["correct"]) for r in rows)
    parsed = sum(bool(r["parsed"]) for r in rows)
    return {"model": model, "tag": tag, "tasks": n,
            "parsed": parsed, "correct": correct,
            "accuracy": round(correct / n, 3) if n else 0.0,
            "tool_acc": acc("tool"), "answer_acc": acc("answer"),
            "parse_rate": round(parsed / n, 3) if n else 0.0,
            "truncated": sum(r.get("finish_reason") == "length" for r in rows),
            "no_output": sum(r.get("scored_from") is None for r in rows),
            "retried": sum(bool(r.get("retried")) for r in rows),
            "max_tok": max_tok,
            "mean_secs": round(sum(r.get("secs") or 0 for r in rows)
                               / max(1, n), 1)}


def main(argv):
    port = os.environ.get("EVAL_PORT", "8083")
    key = os.environ.get("EVAL_KEY", "sk-eval-1234")
    max_tok = int(os.environ.get("EVAL_MAXTOK", DEFAULT_MAXTOK))
    retry_mult = max(1, int(os.environ.get("EVAL_RETRY_MULT", DEFAULT_RETRY_MULT)))
    out_dir = os.environ.get("EVAL_OUT_DIR") or "/tmp/qwenexp"
    os.makedirs(out_dir, exist_ok=True)

    model = argv[1]
    tag = argv[2] if len(argv) > 2 else model.replace("/", "_")
    only = argv[3] if len(argv) > 3 else None
    out = os.path.join(out_dir, f"results-{tag}.jsonl")

    tasks = all_tasks()
    if only:
        keep = set(only.split(","))
        tasks = [t for t in tasks if t["id"] in keep]

    print(f"model={model}  tasks={len(tasks)}  port={port}  max_tok={max_tok}",
          flush=True)
    rows = []
    with open(out, "w") as fh:      # fresh file: stale rows from an old tag lie
        for t in tasks:
            got = {"content": "", "reasoning": "", "finish_reason": None,
                   "usage": {}, "secs": 0.0}
            retried = False
            err = None
            try:
                got = ask(model, t["prompt"], max_tok, port, key)
                if needs_retry(got["content"], got["reasoning"], got["finish_reason"]):
                    retried = True
                    got = ask(model, t["prompt"], max_tok * retry_mult, port, key)
            except Exception as e:  # noqa: BLE001 - a dead server is a finding
                err = f"ERROR {e}"

            text, source = pick_text(got["content"], got["reasoning"])
            if err is None:
                s = score(t, text)
            else:
                s = {"parsed": False, "correct": False, "detail": err}
            if not source:
                # nothing to score: say why, don't silently count it as wrong
                s = {"parsed": False, "correct": False,
                     "detail": (f"truncated at {max_tok * retry_mult} tokens, "
                                f"no content or reasoning"
                                if got["finish_reason"] == "length" else s["detail"])}

            row = {"task": t["id"], "kind": t["kind"], **s,
                   "secs": round(got["secs"], 1),
                   "out_tok": (got["usage"] or {}).get("completion_tokens"),
                   "finish_reason": got["finish_reason"],
                   "scored_from": source,
                   "retried": retried,
                   "raw": text}          # full text: rows must be re-scorable
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            flag = "PASS" if s["correct"] else "FAIL"
            extra = "" if not retried else " (retried)"
            print(f"  {t['id']} {flag:4s} {got['secs']:6.1f}s {extra}"
                  f" {s['detail'][:60]}", flush=True)

    summary = summarise(rows, model, tag, max_tok)
    with open(os.path.join(out_dir, f"summary-{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n" + json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv)
