"""Observer-role rendering for Inkling 2 (the ``tml_v0`` format).

The upstream repo trains an ``observer`` role on Qwen, where a role is just the string after
``<|im_start|>``. Inkling frames messages differently, and the cookbook ``TmlV0Renderer``
refuses any generation role other than ``assistant`` and any prefill. This module builds the
observer turns one level down, from the model's own special tokens:

    context    rendered by the cookbook renderer, exactly as an assistant rollout sees it
    query      «message_user»query«content_text»{question}«end_message»
    observer   «message_model»observer«content_text»{answer}«end_message»«content_model_end_sampling»
    (thinking) «message_model»observer«content_thinking»{reasoning}«end_message»
               «message_model»observer«content_text»{answer}«end_message»«content_model_end_sampling»

Inkling writes its own message header when it samples, so a generation prompt ends after the
query and the observer header is appended here. The content-type token chooses thinking or
not, which is what Qwen's ``<think>`` prefills do upstream. ``tests/test_render.py`` checks
every hand-built piece against the native ``tml_renderers`` output.

Only the free model is allowed, and thinking effort is pinned to 0.2 (the renderer default of
0.9 truncates mid-thought on this model).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import tinker
import torch
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tml_renderers import chat

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
EFFORT = 0.2
QUERY_NAME = "query"
OBSERVER_NAME = "observer"

if not MODEL.endswith(":free"):  # guardrail: this project never calls a paid model
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")


@dataclass(frozen=True)
class ObserverOutput:
    """A sampled observer turn, split into its parts."""

    answer: str
    reasoning: str
    stopped: bool  # False when the turn was cut off or did not parse


class ObserverRenderer:
    """Builds observer prompts, SFT examples and parses observer samples for Inkling 2."""

    def __init__(self, effort: float = EFFORT) -> None:
        self.effort = effort
        self._cookbook = TmlV0Renderer(get_tokenizer(MODEL))
        self._native = self._cookbook._renderer_for_effort(effort)
        self._tokenizer = self._native.tokenizer
        special = self._tokenizer.encode_special
        self._message_user = special("message_user")
        self._message_model = special("message_model")
        self._content_text = special("content_text")
        self._content_thinking = special("content_thinking")
        self._end_message = special("end_message")
        self._end_sampling = special("content_model_end_sampling")

    # --- Token pieces ------------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Text as ordinary tokens: a special-token string in the text stays plain text."""
        return list(self._tokenizer.encode_ordinary(text))

    def decode(self, tokens: Sequence[int]) -> str:
        return self._tokenizer.decode(list(tokens))

    def context_tokens(self, context: Sequence[Message]) -> list[int]:
        """The conversation the query asks about, as the assistant itself is prompted with it."""
        if not context:
            raise ValueError("the observer needs a conversation to be asked about")
        prompt = self._cookbook.build_generation_prompt(list(context), effort=self.effort)
        tokens: list[int] = []
        for chunk in prompt.chunks:
            if not isinstance(chunk, tinker.EncodedTextChunk):
                raise ValueError("observer contexts must be text only")
            tokens.extend(chunk.tokens)
        return tokens

    def query_tokens(self, query: str) -> list[int]:
        return [
            self._message_user,
            *self.encode(QUERY_NAME),
            self._content_text,
            *self.encode(query),
            self._end_message,
        ]

    def header_tokens(self, *, thinking: bool) -> list[int]:
        """The observer header. Its last token decides whether the turn opens with reasoning."""
        content = self._content_thinking if thinking else self._content_text
        return [self._message_model, *self.encode(OBSERVER_NAME), content]

    def completion_tokens(self, answer: str, reasoning: str | None = None) -> list[int]:
        """What the observer writes after its header, through the end-of-turn token."""
        end = [self._end_message, self._end_sampling]
        if reasoning is None:
            return [*self.encode(answer), *end]
        return [
            *self.encode(reasoning),
            self._end_message,
            *self.header_tokens(thinking=False),
            *self.encode(answer),
            *end,
        ]

    @property
    def stop_sequences(self) -> list[int]:
        return [self._end_sampling]

    # --- Prompts and training examples ---------------------------------------------------------

    def prompt_tokens(
        self,
        context: Sequence[Message],
        query: str,
        *,
        thinking: bool,
        prefill: str | None = None,
    ) -> list[int]:
        if thinking and prefill is not None:
            raise ValueError("a prefill starts the answer, so it needs thinking=False")
        tokens = [
            *self.context_tokens(context),
            *self.query_tokens(query),
            *self.header_tokens(thinking=thinking),
        ]
        return tokens + self.encode(prefill) if prefill else tokens

    def generation_prompt(
        self,
        context: Sequence[Message],
        query: str,
        *,
        thinking: bool,
        prefill: str | None = None,
    ) -> tinker.ModelInput:
        return tinker.ModelInput.from_ints(
            self.prompt_tokens(context, query, thinking=thinking, prefill=prefill)
        )

    def sft_example(
        self,
        context: Sequence[Message],
        query: str,
        answer: str,
        reasoning: str | None = None,
    ) -> tuple[tinker.ModelInput, torch.Tensor]:
        """Unshifted tokens and loss weights: 0 on context, query and header, 1 on the rest."""
        prompt = self.prompt_tokens(context, query, thinking=reasoning is not None)
        completion = self.completion_tokens(answer, reasoning)
        weights = torch.cat([torch.zeros(len(prompt)), torch.ones(len(completion))])
        return tinker.ModelInput.from_ints(prompt + completion), weights

    def datum(
        self,
        context: Sequence[Message],
        query: str,
        answer: str,
        reasoning: str | None = None,
        *,
        max_length: int,
    ) -> tinker.Datum:
        model_input, weights = self.sft_example(context, query, answer, reasoning)
        if model_input.length > max_length:
            raise ValueError(f"item needs {model_input.length} tokens, over max_length={max_length}")
        return datum_from_model_input_weights(model_input, weights, reduction="mean")

    # --- Parsing -----------------------------------------------------------------------------

    def parse(self, sampled: Sequence[int], *, thinking: bool) -> ObserverOutput:
        """Split sampled tokens (everything after the header) into reasoning and answer.

        The header is put back first, as the upstream Qwen renderer restores its prefill. A
        turn that was cut off does not parse natively; its decoded text is returned as
        reasoning (thinking) or answer (not thinking) with ``stopped=False``.
        """
        _, parser = self._native.render_for_completion([])
        try:
            messages = parser.parse_tokens([*self.header_tokens(thinking=thinking), *sampled]).messages
        except ValueError:
            text = self.decode([t for t in sampled if not self._tokenizer.is_special_token(t)])
            return ObserverOutput(
                answer="" if thinking else text, reasoning=text if thinking else "", stopped=False
            )
        answer: list[str] = []
        reasoning: list[str] = []
        stopped = False
        for message in messages:
            content = message.content
            if isinstance(content, chat.ModelEndSampling):
                stopped = True
            elif isinstance(content, chat.Thinking):
                reasoning.append(content.text)
            elif isinstance(content, chat.Text):
                answer.append(content.text)
        return ObserverOutput(answer="".join(answer), reasoning="\n".join(reasoning), stopped=stopped)


def assistant_prompt_tokens(
    renderer: ObserverRenderer, messages: Sequence[Message], *, prefill: str | None = None
) -> list[int]:
    """A prompt for the ordinary assistant role with its non-thinking header already written.

    The baselines that ask the assistant itself need this: the cookbook renderer cannot prefill.
    """
    tokens = [
        *renderer.context_tokens(messages),
        renderer._message_model,
        renderer._content_text,
    ]
    return tokens + renderer.encode(prefill) if prefill else tokens
