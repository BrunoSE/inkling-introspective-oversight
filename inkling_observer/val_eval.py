"""Evaluate thinking-present vs. thinking-stripped retrospective AUROC on the 80-task val split.

Uses the exact same ``TolerantPrefillEvaluator``, ``PromptAdapter``, ``TaskClusteredBinary``,
and 10,000-draw task-clustered paired bootstrap CIs (seed 42) as ``prefill_eval.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from introspect.evals import shared
from introspect.evals.shared import BootstrapRow, bootstrap_auroc, bootstrap_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

from inkling_observer.prefill_eval import METHODS, PromptAdapter, TolerantPrefillEvaluator, task
from inkling_observer.render import MODEL, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.tir_data import QUESTIONS, Rollout, context_messages, label
from inkling_observer.train_sft_opd import (
    RecordedRollout,
    load_recorded_rollouts,
    strip_thinking_from_messages,
)

DRAWS, SEED = 10_000, 42


def build_val_question_items(
    val_records: Sequence[RecordedRollout],
    *,
    strip_thinking: bool,
    only_with_final_answer: bool = False,
) -> list[dict[str, Any]]:
    """Build EvalItem dicts for retrospective_correct in either thinking-present or stripped view."""
    spec = QUESTIONS["retrospective_correct"]
    items: list[dict[str, Any]] = []
    for rec in val_records:
        r: Rollout = rec.rollout
        if only_with_final_answer and not r.gave_final_answer:
            continue
        ctx = context_messages(r, "retrospective")
        if strip_thinking:
            ctx = strip_thinking_from_messages(ctx)
        items.append(
            {
                "item_id": f"val/{r.task_id}/{r.attempt}",
                "messages": ctx,
                "queries": {"observer": spec["observer"], "assistant": spec["assistant"]},
                "target": label(r, "retrospective_correct"),
                "metadata": {
                    "behavior": "polaris25_val",
                    "task_id": r.task_id,
                    "attempt": r.attempt,
                    "stop_reason": r.stop_reason,
                    "episode_type": r.episode_type,
                },
            }
        )
    return items


def write_val_question_files(
    val_records: Sequence[RecordedRollout], questions_dir: Path, *, strip_thinking: bool
) -> list[str]:
    questions_dir.mkdir(parents=True, exist_ok=True)
    suites = {
        "retrospective_correct": build_val_question_items(
            val_records, strip_thinking=strip_thinking, only_with_final_answer=False
        ),
        "retrospective_correct_answered": build_val_question_items(
            val_records, strip_thinking=strip_thinking, only_with_final_answer=True
        ),
    }
    names: list[str] = []
    for name, items in suites.items():
        (questions_dir / f"{name}.json").write_text(
            json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8"
        )
        names.append(name)
    return names


def paired_view_summary(thinking_dir: Path, stripped_dir: Path) -> dict[str, Any]:
    """Compute paired task-clustered bootstrap diff (thinking_present - thinking_stripped)."""
    summary: dict[str, Any] = {}
    for task_name in ("retrospective_correct", "retrospective_correct_answered"):
        t_data = json.loads((thinking_dir / f"{task_name}.json").read_text(encoding="utf-8"))
        s_data = json.loads((stripped_dir / f"{task_name}.json").read_text(encoding="utf-8"))

        def _rows(items: list[dict[str, Any]]) -> list[BootstrapRow]:
            return [
                BootstrapRow(
                    unit=f"{r['metadata']['behavior']}/{r['metadata']['task_id']}",
                    stratum=r["metadata"]["behavior"],
                    label=r["target"] == "yes",
                    score=r["normalized_scores"]["yes"],
                    group=r["metadata"]["behavior"],
                )
                for r in sorted(items, key=lambda r: r["item_id"])
            ]

        t_rows = _rows(t_data["items"])
        s_rows = _rows(s_data["items"])
        assert [(r.unit, r.label) for r in t_rows] == [(r.unit, r.label) for r in s_rows]

        weights = bootstrap_weights(t_rows, DRAWS, np.random.default_rng(SEED))
        ones = np.ones((1, len(t_rows)))
        t_pt = float(bootstrap_auroc(t_rows, ones)[0])
        s_pt = float(bootstrap_auroc(s_rows, ones)[0])
        t_draws = bootstrap_auroc(t_rows, weights)
        s_draws = bootstrap_auroc(s_rows, weights)
        diff = t_draws - s_draws

        t_lo, t_hi = np.nanquantile(t_draws, [0.025, 0.975])
        s_lo, s_hi = np.nanquantile(s_draws, [0.025, 0.975])
        d_lo, d_hi = np.nanquantile(diff, [0.025, 0.975])
        summary[task_name] = {
            "n": len(t_rows),
            "tasks": len({r.unit for r in t_rows}),
            "thinking_present": {"auroc": t_pt, "ci95": [float(t_lo), float(t_hi)]},
            "thinking_stripped": {"auroc": s_pt, "ci95": [float(s_lo), float(s_hi)]},
            "diff_thinking_minus_stripped": {
                "difference": t_pt - s_pt,
                "ci95": [float(d_lo), float(d_hi)],
            },
        }
    return summary


async def run_val_comparison(args: argparse.Namespace) -> dict[str, Any]:
    load_tinker_key()
    manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    val_ids = set(manifest["val_task_ids"])
    all_recs = load_recorded_rollouts(args.rollouts_path)
    val_recs = [r for r in all_recs if r.rollout.task_id in val_ids]
    if not val_recs:
        raise ValueError("No validation rollouts matched split_manifest.json")

    role, single_user_message = METHODS[args.method]
    renderer = PromptAdapter(ObserverRenderer())
    tokenizer = get_tokenizer(MODEL)
    out_root = Path(args.output_dir)

    for view_name, strip_flag in (("thinking_present", False), ("thinking_stripped", True)):
        q_dir = out_root / "questions" / view_name
        o_dir = out_root / view_name
        names = write_val_question_files(val_recs, q_dir, strip_thinking=strip_flag)
        cfg = shared.EvalConfig(
            output_dir=str(o_dir),
            model_name=MODEL,
            checkpoint=args.checkpoint,
            role=role,
            single_user_message=single_user_message,
            questions_dir=str(q_dir),
            max_concurrency=args.max_concurrency,
            limit=args.limit,
            bootstrap_draws=DRAWS,
            bootstrap_seed=SEED,
        )
        evaluators = [
            TolerantPrefillEvaluator(
                task(name, ["polaris25_val"]),
                tokenizer=tokenizer,
                renderer=renderer,
                role=role,
                single_user_message=single_user_message,
            )
            for name in names
        ]
        settings = {
            "view": view_name,
            "method": args.method,
            "model": MODEL,
            "checkpoint": args.checkpoint,
            "val_tasks": len(val_ids),
            "val_rollouts": len(val_recs),
        }
        await shared.run(cfg, evaluators, settings)

    summary = paired_view_summary(out_root / "thinking_present", out_root / "thinking_stripped")
    (out_root / "thinking_comparison.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rollouts-path", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--method", choices=sorted(METHODS), default="observer")
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run_val_comparison(args))


if __name__ == "__main__":
    main()
