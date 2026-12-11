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

Scoring rules (they matter — the first version of this file got them wrong):

  * answers are compared by EQUALITY against explicit candidates. A candidate is a
    whole line of the reply or the whole reply, never a search inside prose:
    "384" is a substring of "3840", "36" of "360", "3" of "at position 3", so a
    substring test scores wrong answers as right.
  * `parsed` means "an answer candidate was present", not "the string was
    non-empty", so parse_rate measures something.
  * tool arguments keep substring matching on purpose (t05 accepts "kilomet" for
    kilometres, t11 accepts "m1 pro" for "M1 Pro memory bandwidth").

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

# (id, prompt, expected-normalised-answer, alternate-acceptable-answers)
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

# "The answer is: 384" / "Answer: 384" -> "384". Only a leading label is stripped;
# the rest of the candidate still has to match the whole expected answer.
_LABEL_RE = re.compile(
    r"^(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|result|output)\s*(?:is|:|=)?\s*",
    re.IGNORECASE)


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


def clean_answer(s: str) -> str:
    """Normalise one candidate answer for exact comparison."""
    s = str(s).strip()
    s = s.strip("\"'“”‘’")             # wrapping quotes
    s = re.sub(r"\s+", " ", s).strip()
    s = _LABEL_RE.sub("", s)          # leading "answer:" style label
    s = s.rstrip(" .,;:!?")           # sentence punctuation, never a digit
    s = s.strip("`*_#> \t")           # markdown emphasis / fences / bullets
    s = s.strip("\"'“”‘’")
    s = s.rstrip(" .,;:!?").strip()   # punctuation revealed by the strip above
    return s.lower()


def answer_candidates(raw: str):
    """Explicit answer candidates in a reply, most likely first.

    A candidate is a whole line, the whole reply, or the value after an explicit
    "=" / "→" separator on a line. Never a substring of prose, so "384" cannot
    match "3840" and "3" cannot match "at position 3".
    """
    if not raw or not str(raw).strip():
        return []
    lines = [ln for ln in str(raw).splitlines() if ln.strip()]
    raw_cands = []
    if lines:
        raw_cands.append(lines[-1])   # conventional final line
        raw_cands.append(lines[0])    # terse models answer on line 1
        raw_cands.extend(lines)       # any single line that IS the answer
        # "17 x 23 = 391" / "answer → 391": the value after an explicit
        # separator is a candidate in its own right.
        for ln in lines:
            for sep in ("=", "→"):
                if sep in ln:
                    raw_cands.append(ln.rsplit(sep, 1)[1])
    raw_cands.append(str(raw))        # single-line reply, no newlines
    out = []
    for c in raw_cands:
        c = clean_answer(c)
        if c and c not in out:
            out.append(c)
    return out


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
    """Return dict with parsed / correct / detail for one task reply."""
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
                # intentional: arguments are free text, not single tokens
                bad.append(f"{k}={got!r}")
        return {"parsed": True, "correct": not bad, "detail": "; ".join(bad) or "ok"}

    # answer suite — equality against explicit candidates
    cands = answer_candidates(raw)
    if not cands:
        return {"parsed": False, "correct": False,
                "detail": "empty response" if not raw else "no answer candidate"}
    wants = [w for w in (clean_answer(a) for a in
                         [task["answer"]] + list(task.get("alt") or [])) if w]
    match = next((c for c in cands if c in wants), None)
    if match is not None:
        return {"parsed": True, "correct": True, "detail": f"ok: {match}"}
    return {"parsed": True, "correct": False,
            "detail": f"got {cands[0]!r}, want {' | '.join(wants)!r}"}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        print(json.dumps(all_tasks(), indent=1))
    elif cmd == "score":
        raw, tid = sys.argv[2], sys.argv[3]
        t = [x for x in all_tasks() if x["id"] == tid][0]
        print(json.dumps(score(t, raw)))
    else:
        sys.exit(f"unknown command {cmd!r}; use list|score")
