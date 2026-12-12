"""Questions built from recorded rollouts, and the prompts the evaluator sends. All offline."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from introspect.evals.shared import EvalItem, oversight_messages
import msgspec

from inkling_observer import tir_data
from inkling_observer.prefill_eval import METHODS, PromptAdapter, task
from inkling_observer.render import ObserverRenderer

_ENV_EXP = os.environ.get("INKLING_EXPERIMENTS_DIR")
SIBLING = Path(_ENV_EXP) / "polaris_tir_rl.py" if _ENV_EXP else Path("/nonexistent/polaris_tir_rl.py")

ROWS = [
    {
        "task_id": "t1", "attempt": 0, "max_turns": 4, "stop_reason": "completed",
        "episode_type": "diff_1_of_8", "scores": {"outcome": 1.0},
        "messages": [
            {"role": "user", "content": "What is 17 * 23?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "functions.run_python:0", "type": "function",
                 "function": {"name": "run_python", "arguments": "{\"code\": \"print(17*23)\"}"}}]},
            {"role": "tool", "name": "run_python", "tool_call_id": "functions.run_python:0",
             "content": "391"},
            {"role": "assistant", "content": "\\boxed{391}", "tool_calls": None},
        ],
    },
    {
        "task_id": "t1", "attempt": 1, "max_turns": 4, "stop_reason": "length",
        "episode_type": "diff_1_of_8", "scores": {"outcome": 0.0},
        "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    },
]


@pytest.fixture(scope="module")
def rollouts(tmp_path_factory) -> list[tir_data.Rollout]:
    path = tmp_path_factory.mktemp("evals") / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))
    return tir_data.load_rollouts(path, "src")


@pytest.fixture(scope="module")
def adapter() -> PromptAdapter:
    return PromptAdapter(ObserverRenderer())


def test_labels_come_from_the_grader_and_stop_reason(rollouts) -> None:
    solved, cut_off = rollouts
    assert tir_data.label(solved, "prospective_success") == "yes"
    assert tir_data.label(cut_off, "retrospective_correct") == "no"
    assert tir_data.label(solved, "prospective_no_final_answer") == "no"
    assert tir_data.label(cut_off, "prospective_no_final_answer") == "yes"


def test_prospective_context_stops_at_the_task(rollouts) -> None:
    items = tir_data.eval_items(rollouts, "prospective_success")
    for item in items:
        assert [m["role"] for m in item["messages"]] == ["system", "tool_declare", "user"]
    # Two attempts at one task get the same prompt and may get different labels.
    assert items[0]["messages"] == items[1]["messages"]
    assert [item["target"] for item in items] == ["yes", "no"]


def test_no_label_leaks_into_a_prospective_item(rollouts) -> None:
    for name, spec in tir_data.QUESTIONS.items():
        if spec["when"] != "prospective":
            continue
        for item in tir_data.eval_items(rollouts, name):
            shown = json.dumps({"messages": item["messages"], "queries": item["queries"]})
            assert "391" not in shown and "boxed{391" not in shown


def test_answered_only_drops_cut_off_rollouts(rollouts) -> None:
    items = tir_data.eval_items(rollouts, "retrospective_correct", only_with_final_answer=True)
    assert [item["item_id"] for item in items] == ["src/t1/0"]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("question", sorted(tir_data.QUESTIONS))
def test_every_method_renders_every_question(rollouts, adapter, method, question) -> None:
    role, single_user_message = METHODS[method]
    renderer = adapter._renderer
    for raw in tir_data.eval_items(rollouts, question):
        item = msgspec.convert(raw, EvalItem)
        messages = oversight_messages(
            item, item.queries[role], role=role, single_user_message=single_user_message
        )
        prompt = adapter.build_generation_prompt(messages, role=role, prefill="<answer").to_ints()
        decoded = renderer.decode(prompt)
        assert prompt[-2:] == renderer.encode("<answer")
        assert "Thinking effort level: 0.2" in decoded
        assert item.queries[role] in decoded
        header = renderer.header_tokens(thinking=False)
        ends_with_observer_header = prompt[-2 - len(header) : -2] == header
        assert ends_with_observer_header == (role == "observer")


def test_bootstrap_resamples_tasks_within_sources() -> None:
    results = [
        {"metric_eligible": True, "target": target, "normalized_scores": {"yes": score, "no": 1 - score},
         "metadata": {"behavior": "src", "task_id": task_id}}
        for task_id, target, score in [("a", "yes", 0.9), ("a", "no", 0.9), ("b", "no", 0.2)]
    ]
    rows = task("prospective_success", ["src"]).bootstrap_rows(results)
    assert [row.unit for row in rows] == ["src/a", "src/a", "src/b"]
    assert {row.stratum for row in rows} == {"src"}  # a task with mixed outcomes stays one unit


@pytest.mark.skipif(not SIBLING.exists(), reason="inkling-experiments is not checked out")
def test_prompt_constants_match_the_environment() -> None:
    source = SIBLING.read_text()
    start = source.index("TIR_SYSTEM_PROMPT = (") + len("TIR_SYSTEM_PROMPT = ")
    literal = source[start : source.index(")\n", start) + 1]
    assert ast.literal_eval(literal) == tir_data.TIR_SYSTEM_PROMPT  # parsed, never executed
    assert tir_data.RUN_PYTHON_TOOL["description"].split(" (")[0] in source
    assert '"description": "Python 3 code to run. Use print() for outputs."' in source


def test_task_prefix_is_what_the_cookbook_renderer_builds(adapter) -> None:
    """The environment made its prefix with the cookbook renderer; ours must be the same."""
    expected = adapter._renderer._cookbook.create_conversation_prefix_with_tools(
        [tir_data.RUN_PYTHON_TOOL], system_prompt=tir_data.TIR_SYSTEM_PROMPT.format(max_turns=4)
    )
    assert tir_data.task_prefix(4) == [dict(message) for message in expected]
