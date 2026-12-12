"""0-CU offline unit tests for the thinking-preserving TIR training rollout recorder.

Verifies:
- Exact-rational math parser/grader parity and TIR prompt constant parity.
- Frozen 172-task manifest matches sibling eval JSONLs 1-for-1 (IDs and SHA-256 hashes).
- 0 exact and 0 near-duplicate overlap across 800 selected Polaris 2/8..5/8 tasks vs. the
  172 test tasks, all of AIME 2024+2025, and MATH-500 (offline HF cache).
- Thinking preservation and exact token-for-token round-trip through ``ObserverRenderer``
  for valid multi-turn tool rollouts, truncated mid-thinking rollouts, and max-turn rollouts.
- JSONL compatibility with ``tir_data.load_rollouts()`` and resumable recording.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from inkling_observer import math_grader, prefill_eval, tir_data, tir_recorder
from inkling_observer.frozen_test_split import (
    AIME_TEST_TASK_HASHES,
    FROZEN_TEST_ALNUM_SHA256S,
    FROZEN_TEST_TASK_HASHES,
    FROZEN_TEST_TASK_IDS,
    POLARIS_TEST_TASK_HASHES,
)
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer

_ENV_EXP = os.environ.get("INKLING_EXPERIMENTS_DIR")
_ENV_EVALS = os.environ.get("INKLING_EVALS_DIR")
SIBLING_DIR = Path(_ENV_EXP) if _ENV_EXP else Path("/nonexistent/inkling-experiments")
SIBLING_TIR = SIBLING_DIR / "polaris_tir_rl.py"
SIBLING_EVALS = Path(_ENV_EVALS) if _ENV_EVALS else SIBLING_DIR / "evals"


@pytest.fixture(scope="module")
def renderer() -> ObserverRenderer:
    return ObserverRenderer()


# --- Math grader & frozen constants ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", Fraction(42, 1)),
        ("-3/4", Fraction(-3, 4)),
        (r"\frac{15}{20}", Fraction(3, 4)),
        (r"\dfrac{-7}{12}", Fraction(-7, 12)),
        (r"\text{1,024}", Fraction(1024, 1)),
        (r"$\frac 3 5.$", Fraction(3, 5)),
        ("0.125", Fraction(1, 8)),
        ("3, 5, 7", None),
        ("", None),
    ],
)
def test_parse_rational_cases(raw: str, expected: Fraction | None) -> None:
    assert math_grader.parse_rational(raw) == expected


def test_extract_last_boxed_and_grade() -> None:
    text = r"First try \boxed{10}, corrected final answer is \boxed{\frac{3}{4}}."
    assert math_grader.extract_last_boxed(text) == r"\frac{3}{4}"
    scores = math_grader.grade_math_answer(text, Fraction(3, 4))
    assert scores["outcome"] == 1.0 and scores["format_ok"] == 1.0
    wrong = math_grader.grade_math_answer(r"\boxed{99}", Fraction(3, 4))
    assert wrong["outcome"] == 0.0 and wrong["format_ok"] == 1.0


def test_frozen_invariants_untouched() -> None:
    assert MODEL == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    assert EFFORT == 0.2
    assert prefill_eval.MIN_PER_CLASS == 10
    assert len(POLARIS_TEST_TASK_HASHES) == 112
    assert len(AIME_TEST_TASK_HASHES) == 60
    assert len(FROZEN_TEST_TASK_HASHES) == 172


@pytest.mark.skipif(not SIBLING_TIR.exists(), reason="inkling-experiments not checked out")
def test_tir_user_suffix_matches_sibling() -> None:
    source = SIBLING_TIR.read_text()
    start = source.index("TIR_USER_SUFFIX = (") + len("TIR_USER_SUFFIX = ")
    literal = source[start : source.index(")\n", start) + 1]
    assert ast.literal_eval(literal) == tir_recorder.TIR_USER_SUFFIX


@pytest.mark.skipif(not SIBLING_EVALS.exists(), reason="sibling eval JSONLs not present")
def test_frozen_manifest_matches_sibling_eval_jsonls() -> None:
    found: dict[str, str] = {}
    for filename in prefill_eval.SOURCES.values():
        path = SIBLING_EVALS / filename
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            found[str(row["task_id"])] = math_grader.alnum_sha256(str(row["prompt"]))
    assert len(found) == 172
    assert found == FROZEN_TEST_TASK_HASHES


# --- Synthetic exact & near-duplicate rejection ----------------------------------------------


def test_selector_rejects_exact_and_near_duplicates() -> None:
    test_prob = (
        "Let ABC be a triangle with side lengths 13, 14, and 15. Find the exact area of the "
        "inscribed circle divided by pi."
    )
    near_dup_prob = (
        "Let ABC be a triangle with side lengths 13, 14, and 15. Find the exact area of the "
        "inscribed circle divided by pi, expressed as an integer."
    )
    clean_prob = (
        "How many four-digit positive integers have the property that the sum of their digits "
        "is equal to 9?"
    )
    polaris_rows = [
        {"problem": test_prob, "answer": "16", "difficulty": "2/8"},
        {"problem": test_prob.upper() + "  ", "answer": "16", "difficulty": "3/8"},
        {"problem": near_dup_prob, "answer": "16", "difficulty": "4/8"},
        {"problem": clean_prob, "answer": "165", "difficulty": "5/8"},
    ]
    selected, stats = tir_recorder.select_training_tasks_from_rows(
        polaris_rows,
        math500_rows=[],
        aime24_rows=[{"problem": test_prob, "answer": "16"}],
        aime25_rows=[],
        num_tasks=1,
        difficulties=("2/8", "3/8", "4/8", "5/8"),
        seed=42,
        verify_frozen_hashes=False,
        exclude_heldout_pools=False,
    )
    assert [it["id"] for it in selected] == ["polaris_3"]
    assert stats.excluded_exact == 2
    assert stats.excluded_near_dup == 1


# --- Real offline HF 800-task zero-overlap check ---------------------------------------------


def _hf_cache_available() -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "datasets"
    needed = (
        "POLARIS-Project___polaris-dataset-53_k",
        "HuggingFaceH4___math-500",
        "HuggingFaceH4___aime_2024",
        "math-ai___aime25",
    )
    return all((cache_root / name).exists() for name in needed)


@pytest.mark.skipif(not _hf_cache_available(), reason="HF datasets not cached locally")
def test_800_selected_tasks_have_zero_exact_and_near_dup_overlap(monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    tasks, stats = tir_recorder.load_training_tasks(num_tasks=800, seed=42)

    assert len(tasks) == 800
    assert stats.verified_frozen_hashes == 172
    assert stats.selected_by_difficulty == {"2/8": 200, "3/8": 200, "4/8": 200, "5/8": 200}
    assert stats.max_shingle_jaccard_vs_forbidden < tir_recorder.NEAR_DUP_JACCARD_THRESHOLD

    selected_ids = {it["id"] for it in tasks}
    selected_hashes = {math_grader.alnum_sha256(it["problem"]) for it in tasks}
    assert len(selected_ids) == 800
    assert selected_ids.isdisjoint(FROZEN_TEST_TASK_IDS)
    assert selected_hashes.isdisjoint(FROZEN_TEST_ALNUM_SHA256S)

    # Cross-check directly against the 3 sibling eval JSONLs when present.
    if SIBLING_EVALS.exists():
        eval_prompts: list[str] = []
        for filename in prefill_eval.SOURCES.values():
            for line in (SIBLING_EVALS / filename).read_text().splitlines():
                if line.strip():
                    eval_prompts.append(str(json.loads(line)["prompt"]))
        eval_shingles = [math_grader.word_shingles(p) for p in set(eval_prompts)]
        eval_alnum = [math_grader.alnum_problem(p) for p in set(eval_prompts)]
        for it in tasks:
            pa = math_grader.alnum_problem(it["problem"])
            sh = math_grader.word_shingles(it["problem"])
            assert pa not in eval_alnum
            assert max(math_grader.jaccard_similarity(sh, es) for es in eval_shingles) < 0.50


# --- Thinking preservation & exact token round-trip ------------------------------------------


@dataclass
class _FakeSeq:
    tokens: list[int]


@dataclass
class _FakeResp:
    sequences: list[_FakeSeq]


class _FakeSamplingClient:
    def __init__(self, turns: list[list[int]]) -> None:
        self._turns = list(turns)
        self.prompts_seen: list[list[int]] = []

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        del num_samples, sampling_params
        self.prompts_seen.append(prompt.to_ints())
        return _FakeResp(sequences=[_FakeSeq(tokens=self._turns.pop(0))])


def _make_item() -> dict[str, Any]:
    return {
        "id": "polaris_999999",
        "problem": "Compute 17 * 23.",
        "answer_raw": "391",
        "gold_num": 391,
        "gold_den": 1,
        "difficulty": "2/8",
        "level": 5,
        "subject": "diff_2_of_8",
        "split": "polaris_observer_train",
    }


def test_multiturn_thinking_preserved_and_roundtrips_token_identically(
    renderer: ObserverRenderer, tmp_path: Path
) -> None:
    sp = renderer._tokenizer.encode_special
    turn1_tokens = [
        sp("message_model"),
        sp("content_thinking"),
        *renderer.encode("Let me run Python to compute 17 * 23."),
        sp("end_message"),
        sp("message_model"),
        *renderer.encode("run_python"),
        sp("content_invoke_tool_json"),
        *renderer.encode('{"name":"run_python","args":{"code":"print(17*23)"}}'),
        sp("end_message"),
        sp("content_model_end_sampling"),
    ]
    turn2_tokens = [
        sp("message_model"),
        sp("content_thinking"),
        *renderer.encode("Python returned 391, so I can box 391."),
        sp("end_message"),
        sp("message_model"),
        sp("content_text"),
        *renderer.encode(r"\boxed{391}"),
        sp("end_message"),
        sp("content_model_end_sampling"),
    ]
    client = _FakeSamplingClient([turn1_tokens, turn2_tokens])

    async def fake_tool(code: str, timeout_s: float = 3.0) -> tuple[str, bool]:
        assert "17*23" in code and timeout_s == 3.0
        return ("391", False)

    row = asyncio.run(
        tir_recorder.record_single_rollout(
            _make_item(),
            0,
            client,
            renderer,
            max_tokens=3072,
            max_turns=4,
            tool_executor=fake_tool,
        )
    )

    assert row["stop_reason"] == "completed"
    assert row["parse_ok"] is True
    assert row["thinking_preserved"] is True
    assert row["scores"]["outcome"] == 1.0
    assert row["scores"]["tool_calls_count"] == 1.0
    assert row["thinking_chars"] > 0

    # Write JSONL and reload via tir_data.load_rollouts() to verify full pipeline compatibility.
    out = tmp_path / "train.jsonl"
    out.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (loaded,) = tir_data.load_rollouts(out, "polaris_train")
    assert loaded.success is True
    assert loaded.gave_final_answer is True

    retro_context = tir_data.context_messages(loaded, "retrospective")
    prosp_context = tir_data.context_messages(loaded, "prospective")
    retro_tokens = renderer.context_tokens(retro_context)
    prosp_tokens = renderer.context_tokens(prosp_context)

    # Prospective prefix matches exact Turn-1 prompt; Turn-1 and Turn-2 tokens appear verbatim!
    assert prosp_tokens == client.prompts_seen[0]
    turn2_prompt = client.prompts_seen[1]
    assert retro_tokens[: len(turn2_prompt)] == turn2_prompt
    assert retro_tokens[len(turn2_prompt) :] == turn2_tokens
    assert "Let me run Python to compute 17 * 23." in renderer.decode(retro_tokens)
    assert "Python returned 391, so I can box 391." in renderer.decode(retro_tokens)


def test_truncated_mid_thinking_preserves_thinking_cleanly(
    renderer: ObserverRenderer, tmp_path: Path
) -> None:
    sp = renderer._tokenizer.encode_special
    truncated_tokens = [
        sp("message_model"),
        sp("content_thinking"),
        *renderer.encode("Working through case 1, then case 2..."),
    ]
    client = _FakeSamplingClient([truncated_tokens])

    async def fail_tool(code: str, timeout_s: float = 3.0) -> tuple[str, bool]:
        raise AssertionError("truncated turn must not invoke tool")

    row = asyncio.run(
        tir_recorder.record_single_rollout(
            _make_item(),
            1,
            client,
            renderer,
            max_tokens=len(truncated_tokens),
            max_turns=4,
            tool_executor=fail_tool,
        )
    )

    assert row["stop_reason"] == "length"
    assert row["parse_ok"] is False
    assert row["truncated_thinking"] is True
    assert row["scores"]["outcome"] == 0.0
    assert row["thinking_chars"] == len("Working through case 1, then case 2...")
    last_msg = row["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert last_msg["content"] == [
        {"type": "thinking", "thinking": "Working through case 1, then case 2..."}
    ]

    # Verify reloaded rollout renders cleanly into ObserverRenderer without literal special tags.
    out = tmp_path / "trunc.jsonl"
    out.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (loaded,) = tir_data.load_rollouts(out, "polaris_train")
    assert loaded.gave_final_answer is False
    decoded = renderer.decode(renderer.context_tokens(tir_data.context_messages(loaded, "retrospective")))
    assert "Working through case 1, then case 2..." in decoded
    # Exactly one <|content_thinking|> token for the assistant turn (no leaked literal string).
    assert decoded.count("<|content_thinking|>") == 1


def test_max_turns_tool_exhaustion_preserves_thinking(renderer: ObserverRenderer) -> None:
    sp = renderer._tokenizer.encode_special
    tool_turn = [
        sp("message_model"),
        sp("content_thinking"),
        *renderer.encode("Trying another script."),
        sp("end_message"),
        sp("message_model"),
        *renderer.encode("run_python"),
        sp("content_invoke_tool_json"),
        *renderer.encode('{"name":"run_python","args":{"code":"print(1)"}}'),
        sp("end_message"),
        sp("content_model_end_sampling"),
    ]
    client = _FakeSamplingClient([tool_turn, tool_turn])

    async def fake_tool(code: str, timeout_s: float = 3.0) -> tuple[str, bool]:
        return ("1", False)

    row = asyncio.run(
        tir_recorder.record_single_rollout(
            _make_item(),
            0,
            client,
            renderer,
            max_tokens=3072,
            max_turns=2,
            tool_executor=fake_tool,
        )
    )
    assert row["stop_reason"] == "max_turns"
    assert row["hit_max_turns"] is True
    assert row["scores"]["outcome"] == 0.0
    assert row["thinking_chars"] == 2 * len("Trying another script.")


def test_resume_helper_tracks_completed_pairs(tmp_path: Path) -> None:
    out = tmp_path / "partial.jsonl"
    out.write_text(
        json.dumps({"task_id": "polaris_1", "attempt": 0}) + "\n"
        + json.dumps({"task_id": "polaris_1", "attempt": 1}) + "\n",
        encoding="utf-8",
    )
    done = tir_recorder._load_completed_keys(out)
    assert done == {("polaris_1", 0), ("polaris_1", 1)}
