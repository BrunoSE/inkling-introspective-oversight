"""0-CU offline unit tests for Stage 1 Observer SFT + OPD and validation-view evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from inkling_observer.frozen_test_split import POLARIS_TEST_TASK_HASHES
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer
from inkling_observer.train_sft_opd import (
    EffortTmlV0Renderer,
    RecordedRollout,
    build_observer_sft_items,
    build_validation_sft_items,
    load_recorded_rollouts,
    render_sft_datums,
    split_rollouts_by_task,
    strip_thinking_from_messages,
)
from inkling_observer.val_eval import build_val_question_items, paired_view_summary
from tinker_cookbook.tokenizer_utils import get_tokenizer


@pytest.fixture(scope="module")
def renderer() -> ObserverRenderer:
    return ObserverRenderer()


def _make_rollout_row(
    task_id: str,
    attempt: int,
    *,
    diff: str = "diff_2_of_8",
    outcome: float = 1.0,
    stop_reason: str = "completed",
    tool_errors: int = 0,
    prompt: str | None = None,
) -> dict[str, Any]:
    prob = prompt or f"Find the exact integer value for synthetic problem {task_id}."
    return {
        "task_id": task_id,
        "attempt": attempt,
        "split": "polaris_observer_train",
        "level": 5,
        "episode_type": diff,
        "prompt": prob,
        "gold_answer": "42",
        "effort": EFFORT,
        "max_tokens": 3072,
        "max_turns": 4,
        "stop_reason": stop_reason,
        "parse_ok": stop_reason != "length",
        "truncated_thinking": stop_reason == "length",
        "hit_max_turns": stop_reason == "max_turns",
        "graded_by_env": True,
        "thinking_preserved": True,
        "input_tokens": 200,
        "output_tokens": 120,
        "num_turns": 2,
        "thinking_chars": 40,
        "scores": {
            "correct": outcome,
            "format_ok": 1.0 if stop_reason == "completed" else 0.0,
            "outcome": outcome,
            "success": outcome,
            "shaped_reward": outcome,
            "used_python": 1.0,
            "tool_calls_count": 1.0,
            "tool_errors": float(tool_errors),
            "num_turns": 2.0,
            "hit_max_turns": 1.0 if stop_reason == "max_turns" else 0.0,
            "output_tokens": 120.0,
            "thinking_chars": 40.0,
        },
        "messages": [
            {"role": "user", "content": prob + "\n\nPut answer in \\boxed{}."},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Let me check with Python."}],
                "tool_calls": [
                    {
                        "id": "functions.run_python:0",
                        "type": "function",
                        "function": {"name": "run_python", "arguments": '{"code": "print(42)"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "name": "run_python",
                "tool_call_id": "functions.run_python:0",
                "content": "error: timeout" if tool_errors else "42",
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Got 42, writing final answer."},
                    {"type": "text", "text": r"\boxed{42}" if stop_reason == "completed" else ""},
                ],
                "tool_calls": None,
            },
        ],
    }


def test_strip_thinking_keeps_visible_text_and_tool_calls() -> None:
    row = _make_rollout_row("syn_1", 0)
    stripped = strip_thinking_from_messages(row["messages"])
    assert stripped[1]["content"] == ""
    assert stripped[1]["tool_calls"] == row["messages"][1]["tool_calls"]
    assert stripped[3]["content"] == r"\boxed{42}"
    assert "Let me check with Python." not in json.dumps(stripped)
    assert "Got 42, writing final answer." not in json.dumps(stripped)


def test_split_rollouts_by_task_is_stratified_and_fail_closed(tmp_path: Path) -> None:
    rows = []
    for d in ("diff_2_of_8", "diff_3_of_8", "diff_4_of_8", "diff_5_of_8"):
        for i in range(10):
            tid = f"syn_{d}_{i}"
            rows.append(_make_rollout_row(tid, 0, diff=d))
            rows.append(_make_rollout_row(tid, 1, diff=d, outcome=0.0))
    path = tmp_path / "rollouts.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    records = load_recorded_rollouts(path)
    train_recs, val_recs, manifest = split_rollouts_by_task(records, val_fraction=0.10, seed=42)
    assert len(manifest["train_task_ids"]) == 36
    assert len(manifest["val_task_ids"]) == 4
    assert len(train_recs) == 72 and len(val_recs) == 8
    assert set(manifest["train_task_ids"]).isdisjoint(manifest["val_task_ids"])

    # Fail closed if a frozen test task ID is injected.
    leaked_id = next(iter(POLARIS_TEST_TASK_HASHES))
    leaked_path = tmp_path / "leaked.jsonl"
    leaked_path.write_text(json.dumps(_make_rollout_row(leaked_id, 0)) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEAKAGE BLOCKED"):
        split_rollouts_by_task(load_recorded_rollouts(leaked_path))


def test_sft_items_5050_views_upsample_answered_wrong_and_render_datums(
    renderer: ObserverRenderer, tmp_path: Path
) -> None:
    rows = []
    for i in range(20):
        # Mix of completed-correct, completed-wrong, and length-truncated rollouts.
        rows.append(_make_rollout_row(f"syn_{i}", 0, outcome=1.0, stop_reason="completed"))
        rows.append(
            _make_rollout_row(
                f"syn_{i}",
                1,
                outcome=0.0,
                stop_reason="completed" if i % 2 == 0 else "length",
                tool_errors=1 if i % 3 == 0 else 0,
            )
        )
    path = tmp_path / "mix.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    records = load_recorded_rollouts(path)

    items = build_observer_sft_items(records, seed=42)
    main_retro = [it for it in items if it.question_type == "retrospective_correct"]
    n_present = sum(it.thinking_view == "thinking_present" for it in main_retro)
    n_stripped = sum(it.thinking_view == "thinking_stripped" for it in main_retro)
    assert n_present > 0 and n_stripped > 0 and n_present + n_stripped == len(records)

    # Completed-wrong rollouts (10 of them) get one upsampled opposite-view negative item.
    upsampled = [it for it in items if it.question_type == "retrospective_correct_answered_neg"]
    assert len(upsampled) == 10
    assert all(it.answer == "<answer>no</answer>" for it in upsampled)

    # Prospective items must never contain assistant turns or thinking.
    prosp = [it for it in items if it.thinking_view == "prospective"]
    for it in prosp:
        assert [m["role"] for m in it.context] == ["system", "tool_declare", "user"]
        assert "Let me check with Python." not in json.dumps(it.context)

    datums, skipped = render_sft_datums(items[:16], renderer, max_length=8192)
    assert skipped == 0 and len(datums) == 16
    for d in datums:
        weights = d.loss_fn_inputs["weights"].to_torch()
        # Positive loss only on the short observer answer + stop tokens (<15 tokens).
        assert 1 <= int((weights > 0).sum()) <= 15

    val_suites = build_validation_sft_items(records[:4])
    assert set(val_suites) == {"prospective", "retro_thinking", "retro_visible"}
    assert len(val_suites["retro_thinking"]) == 4
    assert len(val_suites["retro_visible"]) == 4


def test_effort_tml_renderer_pins_low_effort() -> None:
    tok = get_tokenizer(MODEL)
    eff_renderer = EffortTmlV0Renderer(tok, effort=EFFORT)
    prompt = eff_renderer.build_generation_prompt([{"role": "user", "content": "Solve 2+2."}])
    decoded = tok.decode(prompt.to_ints())
    assert "Thinking effort level: 0.2" in decoded


def test_val_eval_builds_paired_views_and_bootstraps(tmp_path: Path) -> None:
    rows = [
        _make_rollout_row(f"syn_{i}", a, outcome=1.0 if (i + a) % 2 == 0 else 0.0)
        for i in range(6)
        for a in (0, 1)
    ]
    path = tmp_path / "val.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    recs = load_recorded_rollouts(path)

    t_items = build_val_question_items(recs, strip_thinking=False)
    s_items = build_val_question_items(recs, strip_thinking=True)
    assert [(i["item_id"], i["target"]) for i in t_items] == [
        (i["item_id"], i["target"]) for i in s_items
    ]
    assert "Let me check with Python." in json.dumps(t_items[0]["messages"])
    assert "Let me check with Python." not in json.dumps(s_items[0]["messages"])

    # Synthetic paired bootstrap smoke test.
    t_dir = tmp_path / "thinking_present"
    s_dir = tmp_path / "thinking_stripped"
    t_dir.mkdir()
    s_dir.mkdir()
    for fname in ("retrospective_correct.json", "retrospective_correct_answered.json"):
        t_scored = [
            {
                "item_id": it["item_id"],
                "target": it["target"],
                "normalized_scores": {"yes": 0.9 if it["target"] == "yes" else 0.1},
                "metadata": it["metadata"],
            }
            for it in t_items
        ]
        s_scored = [
            {
                "item_id": it["item_id"],
                "target": it["target"],
                "normalized_scores": {"yes": 0.6 if it["target"] == "yes" else 0.4},
                "metadata": it["metadata"],
            }
            for it in s_items
        ]
        (t_dir / fname).write_text(json.dumps({"items": t_scored}), encoding="utf-8")
        (s_dir / fname).write_text(json.dumps({"items": s_scored}), encoding="utf-8")

    summary = paired_view_summary(t_dir, s_dir)
    assert summary["retrospective_correct"]["thinking_present"]["auroc"] == 1.0
    assert summary["retrospective_correct"]["diff_thinking_minus_stripped"]["difference"] == 0.0
