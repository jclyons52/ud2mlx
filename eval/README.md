# Task-level eval harness

Two objectively scorable suites (see `evaltasks.py`), 24 tasks total:

| id range | kind   | what it measures                                            |
|----------|--------|-------------------------------------------------------------|
| t01–t16  | tool   | schema-conformant JSON tool call: right tool, right args     |
| a01–a08  | answer | verifiable short answer (arithmetic / string / counting)      |

Engine-agnostic by design: the prompt asks for a JSON object in the message
rather than using native function-call plumbing, so the same prompt is
comparable across builds and runtimes.

## Running

```sh
# any OpenAI-compatible server (oMLX, mlx_lm.server, ...)
mlx_lm.server --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8083

python3 eval/run_eval.py <model-id> <tag> [t01,a01,...]
python3 eval/test_evaltasks.py          # scorer + reply-policy tests, no deps
```

Env: `EVAL_PORT` (8083), `EVAL_KEY`, `EVAL_MAXTOK` (2048), `EVAL_RETRY_MULT`
(2), `EVAL_OUT_DIR` (`/tmp/qwenexp`). Rows land in `results-<tag>.jsonl`, the
roll-up in `summary-<tag>.json`; neither is written into the repo by default.

## Scoring rules

- **Answers are compared by equality against explicit candidates.** A candidate
  is a whole line of the reply, the whole reply, or the value after an explicit
  `=` / `→` separator on a line. Never a search inside prose: `"384"` is a
  substring of `"3840"`, `"36"` of `"360"`, `"3"` of `"at position 3"` — a
  substring test scores wrong answers as right. So `"17 x 23 = 391"` passes and
  `"0.36"` fails against `36`.
- **`parsed` means "an answer candidate was present"**, not "the string was
  non-empty", so `parse_rate` measures something.
- **Tool arguments keep substring matching on purpose** (t05 accepts `kilomet`
  for kilometres, t11 accepts `m1 pro`).
- **`finish_reason` is recorded per row and counted per run.** A reply that hit
  the token budget is `truncated`; a reply with nothing in either channel is
  `no_output`. A truncated-and-empty reply is retried once at
  `EVAL_RETRY_MULT × EVAL_MAXTOK`. A run full of truncations must never be
  quoted as an accuracy number.
- **The thinking channel is scored when content is empty** (`scored_from` says
  which). The old 300-token default was consumed entirely by reasoning on a
  thinking model, so content came back empty and every task scored
  `correct=false`.

## summary schema

```json
{"model": "...", "tag": "...", "tasks": 24, "parsed": 24, "correct": 24,
 "accuracy": 1.0, "tool_acc": 1.0, "answer_acc": 1.0, "parse_rate": 1.0,
 "truncated": 0, "no_output": 0, "retried": 0, "max_tok": 2048, "mean_secs": 15.5}
```

## Known-invalid artifact

`summary-ours-Q2_K_XL-kq-direct.json` (n=24, correct 0, acc 0.0, parse_rate 0.0)
was produced by the pre-fix harness — 300-token budget plus content-only
scoring — and records a harness failure, not the model's quality. It is kept
only as a record of that failure and is marked `"invalid": true`; do not quote
it.

## Tracked summaries: two schemas

These predate this harness and are not interchangeable — check the keys before
scripting a cross-build comparison:

| file | width keys | extras |
|------|-----------|--------|
| `summary-deployed-4bit.json` | `tasks`, `parsed`, `accuracy` | `mean_secs` |
| `summary-ours-v3_3.95bpw.json` | `tasks`, `parsed`, `accuracy` | `mean_secs` |
| `summary-ours-Q3_K_XL-gptq-direct.json` | `n`, `acc`, `parse_rate` | — |
| `summary-ours-Q4_K_M-imatrix.json` | `n`, `acc`, `parse_rate` | — |
| `summary-ours-Q2_K_XL-kq-direct.json` | `n`, `acc`, `parse_rate` | `invalid`, `invalid_reason` |

`run_eval.py` emits the **first** shape (`tasks`/`parsed`/`correct`/`accuracy`/
`tool_acc`/`answer_acc`/`parse_rate`) plus `truncated`/`no_output`/`retried`/
`max_tok`/`mean_secs` — not `n`/`acc`. Re-run a build through it before
comparing numbers produced by different harnesses.
