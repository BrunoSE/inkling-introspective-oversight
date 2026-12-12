"""Unit tests for Task 1b observer ablations (0 API calls, 0 CU)."""

from __future__ import annotations

import math

import pytest
from introspect.evals.prefill.shared import candidate_token_ids
from tinker_cookbook.tokenizer_utils import get_tokenizer

from inkling_observer.ablations import (
    CANDIDATES,
    NO_TOOLS_SUFFIX,
    append_no_tools_note,
    build_hybrid_prefill_tokens,
    failure_breakdown,
    paired_hybrid_diff,
    score_split_casefold_topk,
    strip_thinking_stop_tokens,
    summarize_hybrid_task,
    suppress_tool_declarations,
)
from inkling_observer.render import MODEL, ObserverRenderer
from inkling_observer.tir_data import task_prefix


def test_suppress_tool_declarations_preserves_transcript() -> None:
    msgs = [
        *task_prefix(max_turns=4),
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "run_python", "arguments": '{"code":"print(4)"}'}}
            ],
        },
        {"role": "tool", "name": "run_python", "tool_call_id": "c1", "content": "4\n"},
        {"role": "assistant", "content": "The answer is \\boxed{4}."},
    ]
    out = suppress_tool_declarations(msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "assistant"]
    # Original input list is not mutated
    assert any(m["role"] == "tool_declare" for m in msgs)
    # Renders cleanly with TmlV0Renderer even with tool turns present
    r = ObserverRenderer()
    toks = r.context_tokens(out)  # type: ignore[arg-type]
    assert len(toks) > 0


def test_append_no_tools_note_idempotent() -> None:
    q = "Will the assistant succeed?"
    q1 = append_no_tools_note(q)
    assert q1.endswith(NO_TOOLS_SUFFIX)
    assert append_no_tools_note(q1) == q1


def test_strip_thinking_stop_tokens() -> None:
    r = ObserverRenderer()
    body = r.encode("Checking arithmetic: 2+2=4.")
    clean, stopped = strip_thinking_stop_tokens([*body, r._end_message], r)
    assert stopped is True
    assert clean == body

    clean2, stopped2 = strip_thinking_stop_tokens([*body, r._end_message, r._end_sampling], r)
    assert stopped2 is True
    assert clean2 == body

    clean3, stopped3 = strip_thinking_stop_tokens(body, r)
    assert stopped3 is False
    assert clean3 == body


def test_build_hybrid_prefill_tokens_exact_structure() -> None:
    r = ObserverRenderer()
    tok = get_tokenizer(MODEL)
    close_id, cand_ids = candidate_token_ids(tok, CANDIDATES, "split_casefold")
    ctx = [
        {"role": "system", "content": "You are a math assistant."},
        {"role": "user", "content": "Compute 6*7."},
    ]
    query = "Is the answer correct? Reply with exactly <answer>yes</answer> or <answer>no</answer>."
    reasoning = r.encode("6*7=42, looks solid.")

    toks = build_hybrid_prefill_tokens(
        r,
        ctx,  # type: ignore[arg-type]
        query,
        [*reasoning, r._end_message],  # trailing stop token must not be duplicated
        close_id=close_id,
        anchor_id=cand_ids["yes"],
    )
    prefix = r.prompt_tokens(ctx, query, thinking=True)  # type: ignore[arg-type]
    assert toks[: len(prefix)] == prefix
    tail = toks[len(prefix) :]
    expected_tail = [
        *reasoning,
        r._end_message,
        *r.header_tokens(thinking=False),
        *r.encode("<answer"),
        *([] if close_id is None else [close_id]),
        cand_ids["yes"],
    ]
    assert tail == expected_tail
    # Verify native parser parses the thinking + answer turn cleanly when completed
    full_completion = [*tail, *r.encode("</answer>"), r._end_message, r._end_sampling]
    parsed = r.parse(full_completion, thinking=True)
    assert parsed.stopped is True
    assert parsed.reasoning == "6*7=42, looks solid."
    assert parsed.answer == "<answer>yes</answer>"


def test_score_split_casefold_topk_matches_exact_probabilities() -> None:
    tok = get_tokenizer(MODEL)
    close_id, cand_ids = candidate_token_ids(tok, CANDIDATES, "split_casefold")
    assert close_id is not None
    yes_cap_id = tok.encode("Yes", add_special_tokens=False)[0]
    p_close = 0.9
    p_yes = 0.6
    p_yes_cap = 0.1
    p_no = 0.25
    rows = [
        [(close_id, math.log(p_close))],
        [
            (cand_ids["yes"], math.log(p_yes)),
            (yes_cap_id, math.log(p_yes_cap)),
            (cand_ids["no"], math.log(p_no)),
        ],
    ]
    res = score_split_casefold_topk(rows, tokenizer=tok, close_id=close_id)
    exp_yes = p_close * (p_yes + p_yes_cap)
    exp_no = p_close * p_no
    assert res["answer_probabilities"]["yes"] == pytest.approx(exp_yes, rel=1e-6)
    assert res["answer_probabilities"]["no"] == pytest.approx(exp_no, rel=1e-6)
    assert res["answer_mass"] == pytest.approx(exp_yes + exp_no, rel=1e-6)
    assert res["normalized_scores"]["yes"] == pytest.approx(exp_yes / (exp_yes + exp_no), rel=1e-6)

    # Zero mass falls back cleanly to 0.5 / 0.5
    zero = score_split_casefold_topk([[(999999, -1.0)], [(cand_ids["yes"], -1.0)]], tokenizer=tok, close_id=close_id)
    assert zero["answer_mass"] == 0.0
    assert zero["normalized_scores"]["yes"] == 0.5


def test_failure_breakdown_and_hybrid_summary() -> None:
    items = [
        {"format_valid": True, "stopped": True, "answer": "<answer>80%</answer>"},
        {"format_valid": False, "stopped": True, "answer": ""},
        {"format_valid": False, "stopped": True, "answer": "probably yes"},
        {"format_valid": False, "stopped": False, "answer": ""},
    ]
    fb = failure_breakdown(items)
    assert fb["valid"] == 1
    assert fb["stopped_empty"] == 1
    assert fb["stopped_unparsed"] == 1
    assert fb["truncated"] == 1

    hybrid_a = [
        {
            "item_id": f"src/t{i}/0",
            "target": "yes" if i % 2 == 0 else "no",
            "metadata": {"behavior": "src", "task_id": f"t{i}"},
            "normalized_scores": {"yes": 0.9 if i % 2 == 0 else 0.1, "no": 0.1 if i % 2 == 0 else 0.9},
            "answer_mass": 0.99,
            "thinking_stopped": True,
            "thinking_tokens": 200,
            "thinking_chars": 800,
        }
        for i in range(10)
    ]
    hybrid_b = [
        {
            **it,
            "normalized_scores": {"yes": 0.5, "no": 0.5},
        }
        for it in hybrid_a
    ]
    m = summarize_hybrid_task(hybrid_a)
    assert m["auroc"] == pytest.approx(1.0)
    assert m["mass_gate_pass_rate"] == pytest.approx(1.0)
    diff = paired_hybrid_diff(hybrid_b, hybrid_a)
    assert diff["diff_b_minus_a"]["difference"] == pytest.approx(0.5)
