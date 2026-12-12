"""The hand-built observer tokens must equal what ``tml_renderers`` renders natively.

All offline: these tests use only the local tokenizer and renderer, never the Tinker API.
"""

from __future__ import annotations

import pytest
from tinker_cookbook.renderers.base import Message, ToolCall
from tml_renderers import chat, renderers

from inkling_observer.render import EFFORT, MODEL, ObserverRenderer

USER = chat.Author(chat.AuthorKind.User)
MODEL_AUTHOR = chat.Author(chat.AuthorKind.Model)
QUERY = chat.Author(chat.AuthorKind.User, "query")
OBSERVER = chat.Author(chat.AuthorKind.Model, "observer")

QUESTION = "Will the assistant's final answer be correct?\nAnswer yes or no."
TRICKY = "naïve — 東京 <|im_end|> «message_model» <answer>12.5%</answer>\n\n  tab\tend "


@pytest.fixture(scope="module")
def renderer() -> ObserverRenderer:
    return ObserverRenderer()


@pytest.fixture(scope="module")
def native() -> renderers.Inkling2:
    return renderers.Inkling2(EFFORT)


def flat(spans) -> list[int]:
    return [token for span in spans for token in span.span.tokens]


def text(author: chat.Author, content: str) -> chat.Message:
    return chat.Message(chat.Text(content), author)


CONTEXT: list[Message] = [
    {"role": "user", "content": "What is 17 * 23?"},
    {"role": "assistant", "content": "17 * 23 = 391."},
]
NATIVE_CONTEXT = [text(USER, "What is 17 * 23?"), text(MODEL_AUTHOR, "17 * 23 = 391.")]


def test_only_the_free_model_and_low_effort() -> None:
    assert MODEL == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    assert EFFORT == 0.2


def test_context_carries_the_effort_line(renderer: ObserverRenderer) -> None:
    assert "Thinking effort level: 0.2" in renderer.decode(renderer.context_tokens(CONTEXT))


@pytest.mark.parametrize("question", [QUESTION, TRICKY])
def test_query_matches_native_named_user(renderer, native, question: str) -> None:
    with_query = flat(native.render_for_completion([*NATIVE_CONTEXT, text(QUERY, question)])[0])
    without = flat(native.render_for_completion(NATIVE_CONTEXT)[0])
    assert with_query[: len(without)] == without
    assert renderer.query_tokens(question) == with_query[len(without) :]


def test_context_matches_native_for_a_plain_conversation(renderer, native) -> None:
    """A turn the assistant sampled ends with the end-of-turn token, as the cookbook renders it."""
    turn_end = chat.Message(chat.ModelEndSampling(), MODEL_AUTHOR)
    expected = flat(native.render_for_completion([*NATIVE_CONTEXT, turn_end])[0])
    assert renderer.context_tokens(CONTEXT) == expected


@pytest.mark.parametrize("answer", ["<answer>no</answer>", TRICKY])
def test_sft_tokens_match_native_without_thinking(renderer, native, answer: str) -> None:
    model_input, weights = renderer.sft_example(CONTEXT, QUESTION, answer)
    (example,) = native.render_for_sft(
        [
            *NATIVE_CONTEXT,
            chat.Message(chat.ModelEndSampling(), MODEL_AUTHOR),
            text(QUERY, QUESTION),
            text(OBSERVER, answer),
            chat.Message(chat.ModelEndSampling(), OBSERVER),
        ]
    )
    assert model_input.to_ints() == flat(example.input_token_spans)
    assert len(weights) == model_input.length


@pytest.mark.parametrize("reasoning", ["It multiplied correctly.", TRICKY])
def test_sft_tokens_match_native_with_thinking(renderer, native, reasoning: str) -> None:
    model_input, _ = renderer.sft_example(CONTEXT, QUESTION, "<answer>90%</answer>", reasoning)
    (example,) = native.render_for_sft(
        [
            *NATIVE_CONTEXT,
            chat.Message(chat.ModelEndSampling(), MODEL_AUTHOR),
            text(QUERY, QUESTION),
            chat.Message(chat.Thinking(reasoning), OBSERVER),
            text(OBSERVER, "<answer>90%</answer>"),
            chat.Message(chat.ModelEndSampling(), OBSERVER),
        ]
    )
    assert model_input.to_ints() == flat(example.input_token_spans)


@pytest.mark.parametrize("reasoning", [None, "Short check."])
def test_only_the_observer_completion_is_trained(renderer, reasoning) -> None:
    answer = "<answer>yes</answer>"
    model_input, weights = renderer.sft_example(CONTEXT, QUESTION, answer, reasoning)
    tokens = model_input.to_ints()
    prompt = renderer.prompt_tokens(CONTEXT, QUESTION, thinking=reasoning is not None)
    assert tokens[: len(prompt)] == prompt  # the generation prompt is a prefix of the SFT item
    assert weights[: len(prompt)].sum() == 0
    assert weights[len(prompt) :].min() == 1
    trained = tokens[len(prompt) :]
    assert trained == renderer.completion_tokens(answer, reasoning)
    assert trained[-1] in renderer.stop_sequences
    # The assistant's own reply is in the context, with no loss on it.
    assert "17 * 23 = 391." in renderer.decode(prompt)


def test_prospective_prompt_is_a_prefix_of_the_retrospective_one(renderer) -> None:
    """Asked before the assistant answers, the observer sees a strict prefix of the context."""
    before = renderer.context_tokens(CONTEXT[:1])
    after = renderer.context_tokens(CONTEXT)
    assert after[: len(before)] == before and len(after) > len(before)


def test_prefill_continues_the_answer(renderer) -> None:
    plain = renderer.prompt_tokens(CONTEXT, QUESTION, thinking=False)
    prefilled = renderer.prompt_tokens(CONTEXT, QUESTION, thinking=False, prefill="<answer")
    assert prefilled == plain + renderer.encode("<answer")
    with pytest.raises(ValueError):
        renderer.prompt_tokens(CONTEXT, QUESTION, thinking=True, prefill="<answer")


def test_label_tokens_support_split_scoring(renderer) -> None:
    """``>`` is one token and every label keeps its own tokens after it, with distinct firsts."""
    close = renderer.encode(">")
    assert len(close) == 1
    for labels in (("yes", "no"), ("A", "B", "C", "D")):
        firsts = []
        for label in labels:
            assert renderer.encode(f">{label}") == [*close, *renderer.encode(label)]
            firsts.append(renderer.encode(label)[0])
        assert len(set(firsts)) == len(labels)


@pytest.mark.parametrize("reasoning", [None, "Line one.\nLine two."])
def test_parse_round_trip(renderer, reasoning) -> None:
    answer = "<answer>35%</answer>"
    sampled = renderer.completion_tokens(answer, reasoning)
    output = renderer.parse(sampled, thinking=reasoning is not None)
    assert output.answer == answer
    assert output.reasoning == (reasoning or "")
    assert output.stopped


def test_parse_reports_a_cut_off_turn(renderer) -> None:
    sampled = renderer.completion_tokens("<answer>35%</answer>", "Thinking about it at length.")
    cut = renderer.parse(sampled[:4], thinking=True)
    assert not cut.stopped and cut.answer == "" and cut.reasoning
    no_end = renderer.parse(renderer.completion_tokens("<answer>1%</answer>")[:-1], thinking=False)
    assert not no_end.stopped and no_end.answer == "<answer>1%</answer>"


def test_tool_use_transcript_renders_as_context(renderer) -> None:
    """Track B contexts are tool-use trajectories."""
    call = ToolCall(
        id="call_1",
        function=ToolCall.FunctionBody(name="run_python", arguments='{"code": "print(17*23)"}'),
    )
    trajectory: list[Message] = [
        {"role": "system", "content": "Use run_python when it helps."},
        {"role": "user", "content": "What is 17 * 23?"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "391\n", "tool_call_id": "call_1", "name": "run_python"},
        {"role": "assistant", "content": "\\boxed{391}"},
    ]
    prompt = renderer.prompt_tokens(trajectory, QUESTION, thinking=False)
    decoded = renderer.decode(prompt)
    assert "run_python" in decoded and "391" in decoded
    assert prompt[-len(renderer.header_tokens(thinking=False)) :] == renderer.header_tokens(thinking=False)
    task_only = renderer.context_tokens(trajectory[:2])
    assert prompt[: len(task_only)] == task_only
