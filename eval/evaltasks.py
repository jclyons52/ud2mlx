#!/usr/bin/env python3
"""
Task-level fidelity eval for quantised builds — the measurement the series is missing.

Two suites, both objectively scorable, neither dependent on training-cutoff facts:

  A. STRUCTURED TOOL CALLS (16) — emit a schema-conformant JSON tool decision.
     Scores: parseable? right tool? right argument?
     This is the capability an agent actually lives on, and the first thing to break
     under aggressive quantisation.

  B. VERIFIABLE SHORT ANSWERS (8) — arithmetic / string / counting, single unambiguous
     answer. Catches quality loss that isn't a formatting failure.

Deliberately engine-agnostic: we ask for a JSON object in the message rather than using
native function-call plumbing, so the same prompt is comparable across builds and runtimes.
That measures schema-conformant structured generation, which is the capability at issue.

Usage:  python3 evaltasks.py list
        python3 evaltasks.py score <raw-response> <task-id>
"""
from __future__ import annotations
import json, re, sys

TOOLS = """Available tools (respond with exactly one):
  get_weather(city: string, unit: "celsius" | "fahrenheit")
  read_file(path: string)
  search_web(query: string)
  send_email(to: string, subject: string)
  convert_units(value: number, from: string, to: string)
  calculate(expression: string)"""

INSTR = ('Respond with ONLY a JSON object, no prose and no code fence, in exactly this shape:\n'
         '{"tool": "<tool_name>", "args": {<arguments>}}\n\n')

# (id, prompt, tool, {arg: expected-substring-or-number})
TOOL_TASKS = [
 ("t01", "What's the weather in Sydney right now?",                     "get_weather",  {"city": "sydney"}),
 ("t02", "Read the file /etc/hosts.",                                   "read_file",    {"path": "/etc/hosts"}),
 ("t03", "Search the web for the latest Linux kernel release.",          "search_web",   {"query": "linux kernel"}),
 ("t04", "Email alice@example.com about the deploy being delayed.",      "send_email",   {"to": "alice@example.com"}),
 ("t05", "Convert 100 kilometres to miles.",                            "convert_units",{"value": 100, "from": "kilomet", "to": "mile"}),
 ("t06", "What is 47 times 89?",                                        "calculate",    {"expression": "47"}),
 ("t07", "Check the weather in Tokyo in Fahrenheit.",                   "get_weather",  {"city": "tokyo", "unit": "fahrenheit"}),
 ("t08", "Send bob@example.com a message titled 'Q3 Report'.",           "send_email",   {"to": "bob@example.com", "subject": "q3"}),
 ("t09", "Read the file config.yaml in the current directory.",          "read_file",    {"path": "config.yaml"}),
 ("t10", "Convert 250 grams to ounces.",                                "convert_units",{"value": 250, "from": "gram", "to": "ounce"}),
 ("t11", "Search for 'M1 Pro memory bandwidth'.",                        "search_web",   {"query": "m1 pro"}),
 ("t12", "What is 2 to the power of 16?",                               "calculate",    {"expression": "2"}),
 ("t13", "Get the weather for Melbourne in celsius.",                    "get_weather",  {"city": "melbourne", "unit": "celsius"}),
 ("t14", "Open /var/log/system.log.",                                    "read_file",    {"path": "/var/log/system.log"}),
 ("t15", "Email the team at team@example.com with subject 'Standup notes'.", "send_email", {"to": "team@example.com", "subject": "standup"}),
 ("t16", "Convert 32 fahrenheit to celsius.",                            "convert_units",{"value": 32, "from": "fahrenheit", "to": "celsius"}),
]

# (id, prompt, expected-normalised-answer, alternate-acceptable-strings)
ANSWER_TASKS = [
 ("a01", "What is 128 + 256? Reply with just the number.",                          "384",  []),
 ("a02", "A train travels at 60 km/h for 2.5 hours. How far does it go? Reply with just the number of kilometres.", "150", ["150 km", "150km"]),
 ("a03", "What is 17 multiplied by 23? Reply with just the number.",                 "391",  []),
 ("a04", "How many bytes are in 4 kilobytes, where 1 KB = 1024 bytes? Reply with just the number.", "4096", ["4,096"]),
 ("a05", "Reverse the string 'hermes'. Reply with only the reversed word.",          "semreh", []),
 ("a06", "How many times does the letter 'r' appear in the word 'strawberry'? Reply with just the number.", "3", []),
 ("a07", "What is 15 percent of 240? Reply with just the number.",                   "36",   []),
 ("a08", "Sort these numbers in ascending order and reply with them comma-separated: 5, 12, 3, 9, 1", "1, 3, 5, 9, 12", ["1,3,5,9,12"]),
]


def all_tasks():
    out = []
    for tid, q, tool, args in TOOL_TASKS:
        out.append({"id": tid, "kind": "tool", "prompt": INSTR + TOOLS + "\n\nRequest: " + q,
                    "tool": tool, "args": args})
    for aid, q, ans, alt in ANSWER_TASKS:
        out.append({"id": aid, "kind": "answer",
                    "prompt": q + " Do not explain. Give only the answer.",
                    "answer": ans, "alt": alt})
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def extract_object(text: str):
    """Pull the first JSON object out of a response, tolerating a code fence."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        try:
            return json.loads(fence.group(1))
        except Exception:
            pass
    for m in re.finditer(r"\{", text):
        depth, i = 0, m.start()
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i:j+1])
                    except Exception:
                        break
    return None


def score(task, raw):
    """Return dict with parsed / tool_ok / args_ok / answer_ok."""
    if task["kind"] == "tool":
        obj = extract_object(raw)
        if not isinstance(obj, dict):
            return {"parsed": False, "correct": False, "detail": "no JSON object"}
        tool = _norm(obj.get("tool", ""))
        args = obj.get("args") or {}
        if not isinstance(args, dict):
            return {"parsed": True, "correct": False, "detail": "args not an object"}
        tool_ok = (tool == task["tool"])
        if not tool_ok:
            return {"parsed": True, "correct": False, "detail": f"tool={tool!r}"}
        bad = []
        for k, want in task["args"].items():
            got = args.get(k)
            if got is None:
                bad.append(f"{k} missing"); continue
            if isinstance(want, (int, float)):
                try:
                    if abs(float(got) - float(want)) > 1e-6:
                        bad.append(f"{k}={got}")
                except Exception:
                    bad.append(f"{k}={got!r}")
            elif _norm(want) not in _norm(got):
                bad.append(f"{k}={got!r}")
        return {"parsed": True, "correct": not bad, "detail": "; ".join(bad) or "ok"}
    # answer suite
    txt = _norm(raw)
    alts = [task["answer"]] + task.get("alt", [])
    ok = any(_norm(a) in txt for a in alts)
    return {"parsed": bool(raw), "correct": ok, "detail": txt[:80]}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        print(json.dumps(all_tasks(), indent=1))
    elif cmd == "score":
        raw, tid = sys.argv[2], sys.argv[3]
        t = [x for x in all_tasks() if x["id"] == tid][0]
        print(json.dumps(score(t, raw)))
