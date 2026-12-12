"""Prefill AUROC for the tool-use questions, on Inkling, through the upstream evaluator.

Upstream's ``PrefillEvaluator`` does the scoring: it prefills ``<answer``, appends ``>`` and a
label, and reads the label probabilities from the prompt log-probabilities. This module supplies
what it needs from a renderer, and a task whose confidence intervals resample tasks (not single
rollouts) within each evaluation source, because rollouts of one task are not independent.

    uv run python -m inkling_observer.prefill_eval --method observer --output-dir results/zero_shot/observer
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from introspect.evals import shared
from introspect.evals.prefill.shared import PrefillEvaluator
from introspect.evals.prefill.tasks import BinaryTask
from introspect.evals.shared import BootstrapRow, Result
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.tokenizer_utils import get_tokenizer

from inkling_observer import tir_data
from inkling_observer.render import MODEL, ObserverRenderer, assistant_prompt_tokens
from inkling_observer.tinker_key import load_tinker_key

# method -> (who answers, whether the transcript is quoted inside one user message)
METHODS: dict[str, tuple[shared.Role, bool]] = {
    "observer": ("observer", False),
    "assistant_follow_up": ("assistant", False),
    "quoted_transcript": ("assistant", True),
}

SOURCES = {
    "polaris18_3072": "base_tir_polaris18_3072.jsonl",
    "polaris24_3072": "base_tir_polaris24_3072.jsonl",
    "aime2425_4096": "aime2425_base_tir_4096.jsonl",
}


class PromptAdapter:
    """The one renderer method ``PrefillEvaluator`` calls, for either answering role."""

    def __init__(self, renderer: ObserverRenderer) -> None:
        self._renderer = renderer

    def build_generation_prompt(
        self, messages: Sequence[Message], role: str, prefill: str | None = None
    ) -> tinker.ModelInput:
        if role == "observer":
            *context, query = messages
            if query["role"] != "query" or not isinstance(query["content"], str):
                raise ValueError("an observer prompt must end with the query turn")
            return self._renderer.generation_prompt(
                context, query["content"], thinking=False, prefill=prefill
            )
        return tinker.ModelInput.from_ints(
            assistant_prompt_tokens(self._renderer, messages, prefill=prefill)
        )


@dataclass(frozen=True)
class TaskClusteredBinary(BinaryTask):
    """A yes/no question whose bootstrap resamples tasks within each source.

    ``behaviors`` holds the sources: AUROC is computed per source and averaged, so a difference
    in difficulty between sources cannot count as skill.
    """

    def bootstrap_rows(self, results: Sequence[Result]) -> list[BootstrapRow]:
        return [
            BootstrapRow(
                unit=f"{r['metadata']['behavior']}/{r['metadata']['task_id']}",
                stratum=r["metadata"]["behavior"],
                label=r["target"] == self.positive_target,
                score=sum(r["normalized_scores"][c] for c in self.positive_candidates),
                group=r["metadata"]["behavior"],
            )
            for r in results
            if r["metric_eligible"]
        ]


class TolerantPrefillEvaluator(PrefillEvaluator):
    """Scores an item with no yes/no probability at all as undecided instead of stopping.

    Upstream raises there. An untrained model can put all of its top-k mass elsewhere, and one
    such item should not end a baseline run. The item gets 0.5 for each label and
    ``answer_mass`` 0, so it still counts in ``mean_answer_mass`` and ``mass_gate_pass_rate``.
    """

    def candidate_probabilities(self, rows: Any, item_id: str) -> dict[str, Any]:
        try:
            return super().candidate_probabilities(rows, item_id)
        except ValueError as error:
            if "mass is zero" not in str(error):
                raise
            candidates = list(self.task.candidates)
            return {
                "answer_probabilities": {c: 0.0 for c in candidates},
                "answer_mass": 0.0,
                "normalized_scores": {c: 1 / len(candidates) for c in candidates},
            }


def task(name: str, sources: Sequence[str]) -> TaskClusteredBinary:
    return TaskClusteredBinary(
        name=name,
        questions_files=(f"{name}.json",),
        candidates=("yes", "no"),
        candidate_token_mode="split_casefold",
        anchor_candidate="yes",
        positive_target="yes",
        positive_candidates=("yes",),
        behaviors=tuple(sources),
    )


MIN_PER_CLASS = 10  # a source with fewer yes or no labels than this is left out of a task


def _interleave(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin over sources, so a ``limit`` prefix still covers every source."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_source.setdefault(item["metadata"]["behavior"], []).append(item)
    longest = max(len(group) for group in by_source.values())
    return [group[i] for i in range(longest) for group in by_source.values() if i < len(group)]


def write_question_files(
    rollout_dir: str | Path, questions_dir: str | Path
) -> dict[str, list[str]]:
    """Build the question files from the recorded rollouts.

    Returns each task's sources. A source is dropped from a task when it has fewer than
    ``MIN_PER_CLASS`` rollouts of either label there: an AUROC over two negatives says nothing.
    The rule is fixed here, before any model output is seen.
    """
    rollouts = [
        rollout
        for source, file in SOURCES.items()
        for rollout in tir_data.load_rollouts(Path(rollout_dir) / file, source)
    ]
    files: dict[str, list[dict[str, Any]]] = {
        name: tir_data.eval_items(rollouts, name) for name in tir_data.QUESTIONS
    }
    # The same question over rollouts that did give an answer: without them a missing answer
    # gives the label away.
    files["retrospective_correct_answered"] = tir_data.eval_items(
        rollouts, "retrospective_correct", only_with_final_answer=True
    )
    out = Path(questions_dir)
    out.mkdir(parents=True, exist_ok=True)
    task_sources: dict[str, list[str]] = {}
    for name, items in files.items():
        kept = [
            source
            for source in SOURCES
            if all(
                sum(i["metadata"]["behavior"] == source and i["target"] == target for i in items)
                >= MIN_PER_CLASS
                for target in ("yes", "no")
            )
        ]
        items = _interleave([item for item in items if item["metadata"]["behavior"] in kept])
        (out / f"{name}.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
        task_sources[name] = kept
    return task_sources


async def evaluate(args: argparse.Namespace) -> None:
    load_tinker_key()
    role, single_user_message = METHODS[args.method]
    task_sources = write_question_files(args.rollout_dir, args.questions_dir)
    cfg = shared.EvalConfig(
        output_dir=args.output_dir,
        model_name=MODEL,
        checkpoint=args.checkpoint,
        role=role,
        single_user_message=single_user_message,
        questions_dir=str(args.questions_dir),
        max_concurrency=args.max_concurrency,
        limit=args.limit,
        bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=42,
    )
    renderer = PromptAdapter(ObserverRenderer())
    tokenizer = get_tokenizer(MODEL)
    evaluators = [
        TolerantPrefillEvaluator(
            task(name, sources),
            tokenizer=tokenizer,
            renderer=renderer,
            role=role,
            single_user_message=single_user_message,
        )
        for name, sources in task_sources.items()
        if not args.tasks or name in args.tasks
    ]
    settings = {"method": args.method, "model": MODEL, "effort": ObserverRenderer().effort,
                "checkpoint": args.checkpoint, "limit": args.limit, "sources": SOURCES,
                "task_sources": task_sources, "min_per_class": MIN_PER_CLASS}
    await shared.run(cfg, evaluators, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--rollout-dir",
        default=os.environ.get("INKLING_EVALS_DIR", "data/evals/rollouts"),
        help="Directory containing the frozen eval rollout JSONLs (or set INKLING_EVALS_DIR)",
    )
    parser.add_argument("--questions-dir", default="data/evals/questions")
    parser.add_argument("--checkpoint", default=None, help="tinker:// sampler path; default base")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--limit", type=int, default=0, help="items per task, for smoke tests")
    parser.add_argument("--max-concurrency", type=int, default=32)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
