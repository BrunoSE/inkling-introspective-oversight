"""0-CU offline unit tests for Stage 2 Thinking-Mode Observer GRPO RL + reasoning eval.

Verifies:
- Strict ``<answer>X%</answer>`` parsing (valid, decimals, multi-tag rejection, out-of-range).
- Brier scoring rule strict properness (unique maximum at true probability ``q``) and
  strict format/truncation failure penalty below the worst valid reward.
- Fail-closed 0-leakage guardrails against the 172 frozen test tasks & AIME 24+25.
- Prospective task-level empirical targets + retrospective 50/50 views & answered-wrong upsampling.
- ``ObserverBrierEnv`` thinking-mode prompt rendering and step scoring.
- Reasoning eval AUROC/Brier/ECE/paired bootstrap aggregation (including unparsed imputation).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inkling_observer.frozen_test_split import AIME_TEST_TASK_HASHES, POLARIS_TEST_TASK_HASHES
from inkling_observer.reasoning_eval import (
    compute_ece,
    paired_reasoning_diff,
    summarize_reasoning_task,
)
from inkling_observer.render import EFFORT, MODEL, ObserverOutput, ObserverRenderer
from inkling_observer.train_rl_opd import (
    INVALID_FORMAT_PENALTY,
    ObserverBrierEnv,
    build_rl_items,
    parse_strict_percentage,
    score_observer_output,
)
from inkling_observer.train_sft_opd import load_recorded_rollouts


@pytest.fixture(scope="module")
def renderer() -> ObserverRenderer:
    return ObserverRenderer()


# --- Strict percentage parser ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_p", "expected_strict"),
    [
        ("<answer>0%</answer>", 0.0, True),
        ("<answer>100%</answer>", 1.0, True),
        ("Some explanation.\n<answer>72.5%</answer>\n", 0.725, True),
        ("<answer> 40 % </answer>", 0.40, True),
        ("<answer>50%</answer> trailing words", 0.50, False),
        ("<answer>50</answer>", None, False),  # missing %
        ("<answer>101%</answer>", None, False),  # out of range
        ("<answer>-5%</answer>", None, False),  # negative
        ("<answer>10%</answer> <answer>20%</answer>", None, False),  # duplicate tags
        ("I think 50%.", None, False),  # no tag
        ("", None, False),
    ],
)
def test_parse_strict_percentage(
    text: str, expected_p: float | None, expected_strict: bool
) -> None:
    p, strict = parse_strict_percentage(text)
    assert p == expected_p
    assert strict is expected_strict


# --- Strict properness of Brier reward & format failure penalty ------------------------------


@pytest.mark.parametrize("true_q", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_brier_reward_is_strictly_proper(true_q: float) -> None:
    """Expected reward over Bernoulli(true_q) is uniquely maximized at p == true_q."""
    grid = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    expected_rewards = {}
    for p in grid:
        out = ObserverOutput(answer=f"<answer>{p * 100:.1f}%</answer>", reasoning="ok", stopped=True)
        r1, _ = score_observer_output(out, 1.0)
        r0, _ = score_observer_output(out, 0.0)
        expected_rewards[p] = true_q * r1 + (1.0 - true_q) * r0
    best_p = max(expected_rewards, key=expected_rewards.__getitem__)
    assert best_p == true_q
    for p in grid:
        if p != true_q:
            assert expected_rewards[true_q] > expected_rewards[p]


def test_format_and_truncation_failures_get_strict_penalty() -> None:
    # Worst valid prediction (p=0.0 on y=1.0) still beats truncated or unparseable outputs.
    worst_valid = ObserverOutput(answer="<answer>0%</answer>", reasoning="thought", stopped=True)
    r_worst_valid, m_valid = score_observer_output(worst_valid, 1.0, format_bonus=0.05)
    assert r_worst_valid == pytest.approx(0.05)
    assert m_valid["format_valid"] == 1.0

    truncated = ObserverOutput(answer="<answer>100%</answer>", reasoning="cut", stopped=False)
    r_trunc, m_trunc = score_observer_output(truncated, 1.0)
    assert r_trunc == INVALID_FORMAT_PENALTY < 0.0 < r_worst_valid
    assert m_trunc["format_valid"] == 0.0 and m_trunc["stopped"] == 0.0

    malformed = ObserverOutput(answer="probably 80%", reasoning="thought", stopped=True)
    r_bad, m_bad = score_observer_output(malformed, 1.0)
    assert r_bad == INVALID_FORMAT_PENALTY < 0.0 < r_worst_valid
    assert m_bad["format_valid"] == 0.0


# --- Zero-leakage & RL pool construction -----------------------------------------------------


def _row(
    task_id: str,
    attempt: int,
    *,
    outcome: float = 1.0,
    stop_reason: str = "completed",
    prompt: str | None = None,
) -> dict[str, Any]:
    prob = prompt or f"Synthetic competition math task {task_id}."
    return {
        "task_id": task_id,
        "attempt": attempt,
        "split": "polaris_observer_train",
        "level": 5,
        "episode_type": "diff_2_of_8",
        "prompt": prob,
        "gold_answer": "7",
        "effort": EFFORT,
        "max_tokens": 3072,
        "max_turns": 4,
        "stop_reason": stop_reason,
        "parse_ok": stop_reason != "length",
        "truncated_thinking": stop_reason == "length",
        "hit_max_turns": stop_reason == "max_turns",
        "graded_by_env": True,
        "thinking_preserved": True,
        "input_tokens": 100,
        "output_tokens": 80,
        "num_turns": 1,
        "thinking_chars": 25,
        "scores": {"outcome": outcome, "used_python": 0.0, "tool_errors": 0.0},
        "messages": [
            {"role": "user", "content": prob},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking algebra."},
                    {"type": "text", "text": r"\boxed{7}" if stop_reason == "completed" else ""},
                ],
                "tool_calls": None,
            },
        ],
    }


def test_build_rl_items_targets_views_and_zero_leakage(tmp_path: Path) -> None:
    rows = [
        # t1: 1/2 success, 0/2 no_final_answer, 1 answered-wrong rollout (upsampled!)
        _row("syn_t1", 0, outcome=1.0, stop_reason="completed"),
        _row("syn_t1", 1, outcome=0.0, stop_reason="completed"),
        # t2: 0/2 success, 2/2 no_final_answer
        _row("syn_t2", 0, outcome=0.0, stop_reason="length"),
        _row("syn_t2", 1, outcome=0.0, stop_reason="max_turns"),
    ]
    p = tmp_path / "rl.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    recs = load_recorded_rollouts(p)
    pools = build_rl_items(recs, seed=42, use_jeffreys=False, upsample_answered_wrong=True)

    ps = {it.task_id: it.target for it in pools["prospective_success"]}
    pn = {it.task_id: it.target for it in pools["prospective_no_final_answer"]}
    assert ps == {"syn_t1": 0.5, "syn_t2": 0.0}
    assert pn == {"syn_t1": 0.0, "syn_t2": 1.0}

    # Prospective items must never contain assistant turns or thinking.
    for it in pools["prospective_success"] + pools["prospective_no_final_answer"]:
        assert [m["role"] for m in it.context] == ["system", "tool_declare", "user"]
        assert "Checking algebra." not in json.dumps(it.context)

    # 4 rollouts + 1 upsampled answered-wrong copy = 5 retrospective items.
    assert len(pools["retrospective_correct"]) == 5

    # Fail closed on frozen Polaris or AIME task IDs.
    for leaked_id in (next(iter(POLARIS_TEST_TASK_HASHES)), next(iter(AIME_TEST_TASK_HASHES))):
        lp = tmp_path / f"leak_{leaked_id}.jsonl"
        lp.write_text(json.dumps(_row(leaked_id, 0)) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="LEAKAGE BLOCKED"):
            build_rl_items(load_recorded_rollouts(lp))


def test_observer_brier_env_renders_thinking_prompt_and_scores(
    renderer: ObserverRenderer, tmp_path: Path
) -> None:
    p = tmp_path / "one.jsonl"
    p.write_text(json.dumps(_row("syn_env", 0, outcome=1.0)) + "\n", encoding="utf-8")
    pools = build_rl_items(load_recorded_rollouts(p), seed=42)
    item = pools["retrospective_correct"][0]
    env = ObserverBrierEnv(item, renderer)

    obs, stop = asyncio.run(env.initial_observation())
    assert stop == renderer.stop_sequences
    header = renderer.header_tokens(thinking=True)
    assert obs.to_ints()[-len(header) :] == header

    action = renderer.completion_tokens("<answer>80%</answer>", reasoning="Looks solid.")
    res = asyncio.run(env.step(action))
    assert res.episode_done is True
    assert res.metrics["format_valid"] == 1.0
    assert res.metrics["brier_loss"] == pytest.approx(0.04)
    assert res.reward == pytest.approx(1.0 - 0.04 + 0.05)


# --- Reasoning eval metrics & paired bootstrap -----------------------------------------------


def test_reasoning_eval_metrics_ece_and_paired_diff() -> None:
    assert MODEL == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    assert compute_ece([0.0, 1.0], [False, True]) == pytest.approx(0.0)
    assert compute_ece([1.0, 0.0], [False, True]) == pytest.approx(1.0)

    items_a = [
        {
            "item_id": f"src/t{i}/{a}",
            "target": "yes" if i < 4 else "no",
            "metadata": {"behavior": "src", "task_id": f"t{i}"},
            "prediction": 0.6 if i < 4 else 0.5,
            "format_valid": True,
            "stopped": True,
            "output_tokens": 100,
            "thinking_chars": 250,
        }
        for i in range(8)
        for a in (0, 1)
    ]
    items_b = [
        {
            **it,
            "prediction": None if idx == 0 else (0.9 if it["target"] == "yes" else 0.1),
            "format_valid": idx != 0,
            "stopped": idx != 0,
        }
        for idx, it in enumerate(items_a)
    ]
    m_b = summarize_reasoning_task(items_b)
    assert m_b["format_valid_rate"] == pytest.approx(15 / 16)
    assert m_b["auroc_parsed"] == pytest.approx(1.0)
    assert m_b["auroc"] == pytest.approx(1.0)  # imputed 0.5 still strictly above 0.1 negatives

    diff = paired_reasoning_diff(items_a, items_b)
    assert diff["a"]["auroc"] == pytest.approx(1.0)
    assert diff["diff_b_minus_a"]["difference"] == pytest.approx(0.0)
