#!/usr/bin/env python3
"""Regression tests for the eval scorer and the reply-handling policy.

Runs with no dependencies (stdlib only), as a script or under pytest:

    python3 eval/test_evaltasks.py
    python3 -m pytest eval/test_evaltasks.py

The first block pins the bug that made eval/summary-ours-Q2_K_XL-kq-direct.json
read 0/24: the old scorer was a substring test, so "384" passed on "3840".
`_legacy_answer_score` is that old implementation, kept here so the tests prove
they catch the regression rather than just agreeing with the new code.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaltasks import all_tasks, answer_candidates, clean_answer, score  # noqa: E402
import run_eval  # noqa: E402


def task_by_id(tid):
    return next(t for t in all_tasks() if t["id"] == tid)


def _legacy_norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _legacy_answer_score(task, raw):
    """The pre-fix scorer (substring over the whole reply, parsed=bool(raw))."""
    txt = _legacy_norm(raw)
    alts = [task["answer"]] + task.get("alt", [])
    return {"parsed": bool(raw),
            "correct": any(_legacy_norm(a) in txt for a in alts)}


# --- answer equality: the substring false positives ---------------------------

def test_legacy_scorer_reproduces_false_positives():
    """Guard: the failures below are real regressions, not hypotheticals."""
    cases = [("a01", "3840"), ("a07", "360"), ("a06", "2, at position 3"),
             ("a02", "1500"), ("a04", "40960")]
    for tid, reply in cases:
        assert _legacy_answer_score(task_by_id(tid), reply)["correct"], (tid, reply)


def test_near_misses_do_not_pass():
    cases = [("a01", "3840"), ("a07", "360"), ("a02", "1500"),
             ("a04", "40,960"), ("a03", "3910"),
             ("a06", "2, at position 3"),      # contains "3", answer is 3
             ("a06", "it appears 3 times in strawberry? no, twice"),
             ("a08", "5, 12, 3, 9, 1")]        # the input order, not sorted
    for tid, reply in cases:
        s = score(task_by_id(tid), reply)
        assert s["correct"] is False, (tid, reply, s)
        assert s["parsed"] is True, (tid, reply, s)   # a candidate WAS present


def test_exact_answers_pass():
    cases = [("a01", "384"), ("a02", "150"), ("a02", "150 km"),
             ("a02", "150km"), ("a03", "391"), ("a04", "4096"),
             ("a04", "4,096"), ("a05", "semreh"), ("a06", "3"),
             ("a07", "36"), ("a08", "1, 3, 5, 9, 12"), ("a08", "1,3,5,9,12")]
    for tid, reply in cases:
        s = score(task_by_id(tid), reply)
        assert s["correct"] is True, (tid, reply, s)


def test_answer_is_found_on_its_own_line_or_after_a_label():
    cases = [("a01", "384\n"),
             ("a01", "Answer: 384"),
             ("a01", "The answer is 384."),
             ("a01", "Let me add those.\n384"),
             ("a05", "```\nsemreh\n```")]
    for tid, reply in cases:
        assert score(task_by_id(tid), reply)["correct"] is True, (tid, reply)


def test_empty_reply_is_unparsed_not_wrong():
    for reply in ["", "   \n\n  "]:
        for tid in ("a01", "t01"):
            s = score(task_by_id(tid), reply)
            assert s["parsed"] is False and s["correct"] is False, (tid, reply, s)
    assert score(task_by_id("a01"), "")["detail"] == "empty response"


def test_clean_answer_strips_noise_but_keeps_digits():
    assert clean_answer("  **384**. ") == "384"
    assert clean_answer("`1, 3, 5, 9, 12`") == "1, 3, 5, 9, 12"
    assert clean_answer("Answer: 4,096") == "4,096"
    assert clean_answer('"semreh"') == "semreh"


def test_candidates_never_index_inside_prose():
    cands = answer_candidates("2, at position 3")
    assert "3" not in cands and cands[0] == "2, at position 3"


def test_explicit_separator_yields_a_candidate_but_not_a_substring():
    # correct answer plus its working on one line: the value after "=" is the
    # candidate, so this passes
    assert score(task_by_id("a03"), "17 x 23 = 391")["correct"] is True
    assert score(task_by_id("a01"), "128 + 256 = 384")["correct"] is True
    # the separator rule must not resurrect substring matching
    assert score(task_by_id("a01"), "3840 = 384 * 10")["correct"] is False
    assert score(task_by_id("a07"), "0.36 = 36 / 100")["correct"] is False


# --- tool suite ---------------------------------------------------------------

def test_tool_task_scores_json_in_fence_and_prose():
    reply = ('Sure.\n```json\n{"tool": "get_weather", '
             '"args": {"city": "Sydney"}}\n```')
    assert score(task_by_id("t01"), reply)["correct"] is True


def test_tool_task_rejects_wrong_tool_and_missing_arg():
    wrong = '{"tool": "search_web", "args": {"query": "sydney weather"}}'
    s = score(task_by_id("t01"), wrong)
    assert s["parsed"] is True and s["correct"] is False
    missing = '{"tool": "get_weather", "args": {"unit": "celsius"}}'
    s = score(task_by_id("t01"), missing)
    assert s["parsed"] is True and s["correct"] is False
    assert "city missing" in s["detail"]


# --- reply handling: the truncated-thinking-model signature ------------------

def test_reasoning_is_used_when_content_is_empty():
    text, source = run_eval.pick_text("", "thought ... 384")
    assert source == "reasoning" and text == "thought ... 384"
    text, source = run_eval.pick_text("384", "thought")
    assert source == "content" and text == "384"
    assert run_eval.pick_text("", "") == ("", None)


def test_truncated_empty_content_triggers_retry_and_is_flagged():
    # finish_reason=length with no content: retry, whatever the thinking channel
    # holds (a truncated monologue is not an answer)
    assert run_eval.needs_retry("", "", "length") is True
    assert run_eval.needs_retry("", "thinking...", "length") is True
    # stopped normally with no content: nothing to retry, still unparsed
    assert run_eval.needs_retry("", "", "stop") is False
    assert run_eval.needs_retry("", "thinking...", "stop") is False
    # real content under the budget: score it
    assert run_eval.needs_retry("384", "", "stop") is False


def test_default_budget_is_not_300():
    assert run_eval.DEFAULT_MAXTOK >= 1024, run_eval.DEFAULT_MAXTOK


def test_summary_counts_truncation():
    """A run that only ever returns finish_reason=length must not report 0/24
    as if the model got everything wrong."""
    rows = [{"task": "a01", "kind": "answer", "correct": False, "parsed": False,
             "finish_reason": "length", "scored_from": None, "retried": True,
             "secs": 1.0}]
    summary = run_eval.summarise(rows, "m", "t", 2048)
    assert summary["truncated"] == 1, summary
    assert summary["no_output"] == 1, summary
    assert summary["retried"] == 1, summary
    assert summary["parse_rate"] == 0.0 and summary["accuracy"] == 0.0


def test_summarise_is_the_function_main_writes():
    """main() must build its summary through run_eval.summarise, so the counters
    the test pins are the counters a run reports."""
    import inspect
    src = inspect.getsource(run_eval.main)
    assert "summarise(" in src
    # and the per-run counters must come from the rows, not a parallel tally
    assert "tot += 1" not in src and "retried_n" not in src


def test_summarise_over_mixed_rows():
    rows = [{"task": "t01", "kind": "tool", "correct": True, "parsed": True,
             "finish_reason": "stop", "scored_from": "content", "retried": False,
             "secs": 2.0},
            {"task": "a01", "kind": "answer", "correct": True, "parsed": True,
             "finish_reason": "stop", "scored_from": "reasoning",
             "retried": False, "secs": 4.0},
            {"task": "a02", "kind": "answer", "correct": False, "parsed": False,
             "finish_reason": "length", "scored_from": None, "retried": True,
             "secs": 6.0}]
    s = run_eval.summarise(rows, "m", "t", 2048)
    assert s["tasks"] == 3 and s["correct"] == 2 and s["parsed"] == 2, s
    assert s["tool_acc"] == 1.0 and s["answer_acc"] == 0.5, s
    assert s["truncated"] == 1 and s["no_output"] == 1 and s["retried"] == 1, s
    assert s["mean_secs"] == 4.0, s


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
