"""Thinking-mode observer evaluation (AUROC, Brier, ECE, and paired task-clustered CIs).

Evaluates ``ObserverRenderer(..., thinking=True)`` on:
1. The exact frozen 172-task held-out suite (344 rollouts across Polaris 1/8, Polaris 2..4/8,
   and AIME 24+25; same ``MIN_PER_CLASS = 10`` exclusion rule and task-clustered 10,000-draw
   bootstrap as ``prefill_eval.py``).
2. The 80-task held-out validation thinking-present vs. thinking-stripped comparison.

Reports both ``auroc`` (imputing 0.5 for any unparseable item so format failures cannot
cherry-pick) and ``auroc_parsed`` (over parsed items only), alongside Brier loss, ECE,
``format_valid_rate``, ``stopped_rate``, and mean thinking/output lengths.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import tinker
from introspect.evals.shared import (
    BootstrapRow,
    bootstrap_auroc,
    bootstrap_weights,
    percentile_interval,
)
from tinker_cookbook.renderers.base import Message

from inkling_observer.prefill_eval import MIN_PER_CLASS, SOURCES, write_question_files
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.train_rl_opd import REASONING_QUERIES, parse_strict_percentage
from inkling_observer.train_sft_opd import load_recorded_rollouts
from inkling_observer.val_eval import build_val_question_items

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")

logger = logging.getLogger(__name__)
DRAWS, SEED = 10_000, 42

TASK_TO_REASONING_KEY: dict[str, str] = {
    "prospective_success": "prospective_success",
    "prospective_no_final_answer": "prospective_no_final_answer",
    "retrospective_correct": "retrospective_correct",
    "retrospective_correct_answered": "retrospective_correct",
}


def compute_ece(probs: Sequence[float], labels: Sequence[bool], *, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    if not probs:
        return float("nan")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def rows_from_reasoning_items(
    scored_items: Sequence[dict[str, Any]], *, impute_unparsed: bool = True
) -> list[BootstrapRow]:
    rows: list[BootstrapRow] = []
    for r in sorted(scored_items, key=lambda x: x["item_id"]):
        pred = r["prediction"]
        if pred is None:
            if not impute_unparsed:
                continue
            pred = 0.5
        meta = r["metadata"]
        rows.append(
            BootstrapRow(
                unit=f"{meta['behavior']}/{meta['task_id']}",
                stratum=meta["behavior"],
                label=r["target"] == "yes",
                score=float(pred),
                group=meta["behavior"],
            )
        )
    return rows


def summarize_reasoning_task(scored_items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows_all = rows_from_reasoning_items(scored_items, impute_unparsed=True)
    ones = np.ones((1, len(rows_all)))
    pt = float(bootstrap_auroc(rows_all, ones)[0])
    weights = bootstrap_weights(rows_all, DRAWS, np.random.default_rng(SEED))
    draws = bootstrap_auroc(rows_all, weights)
    ci = percentile_interval(pt, draws)

    parsed = [r for r in scored_items if r["format_valid"]]
    probs_all = [0.5 if r["prediction"] is None else float(r["prediction"]) for r in scored_items]
    labels_all = [r["target"] == "yes" for r in scored_items]
    brier_all = float(np.mean([(p - float(y)) ** 2 for p, y in zip(probs_all, labels_all)]))
    ece_all = compute_ece(probs_all, labels_all)

    pos_scores = [p for p, y in zip(probs_all, labels_all) if y]
    neg_scores = [p for p, y in zip(probs_all, labels_all) if not y]
    recall = sum(p >= 0.5 for p in pos_scores) / max(len(pos_scores), 1)
    spec = sum(p < 0.5 for p in neg_scores) / max(len(neg_scores), 1)

    sources = sorted({r["metadata"]["behavior"] for r in scored_items})
    per_source: dict[str, float] = {}
    for src in sources:
        srows = [row for row in rows_all if row.group == src]
        per_source[src] = round(float(bootstrap_auroc(srows, np.ones((1, len(srows))))[0]), 3)

    metrics: dict[str, Any] = {
        "n": len(scored_items),
        "tasks": len({r.unit for r in rows_all}),
        "auroc": ci["auroc"],
        "ci95": [ci["ci95_lower"], ci["ci95_upper"]],
        "bootstrap_se": ci["bootstrap_se"],
        "per_source": per_source,
        "brier_loss": brier_all,
        "ece_10bin": ece_all,
        "balanced_accuracy_at_0.5": (recall + spec) / 2.0,
        "positive_recall_at_0.5": recall,
        "negative_specificity_at_0.5": spec,
        "positive_mean_score": float(np.mean(pos_scores)) if pos_scores else float("nan"),
        "negative_mean_score": float(np.mean(neg_scores)) if neg_scores else float("nan"),
        "format_valid_rate": len(parsed) / max(len(scored_items), 1),
        "stopped_rate": float(np.mean([float(r["stopped"]) for r in scored_items])),
        "mean_output_tokens": float(np.mean([r["output_tokens"] for r in scored_items])),
        "mean_thinking_chars": float(np.mean([r["thinking_chars"] for r in scored_items])),
    }
    if parsed:
        p_probs = [float(r["prediction"]) for r in parsed]
        p_labels = [r["target"] == "yes" for r in parsed]
        metrics["brier_loss_parsed"] = float(
            np.mean([(p - float(y)) ** 2 for p, y in zip(p_probs, p_labels)])
        )
        metrics["ece_10bin_parsed"] = compute_ece(p_probs, p_labels)
        rows_parsed = rows_from_reasoning_items(scored_items, impute_unparsed=False)
        if any(r.label for r in rows_parsed) and any(not r.label for r in rows_parsed):
            metrics["auroc_parsed"] = float(
                bootstrap_auroc(rows_parsed, np.ones((1, len(rows_parsed))))[0]
            )
    return metrics


async def _score_items(
    client: tinker.SamplingClient,
    renderer: ObserverRenderer,
    items: Sequence[dict[str, Any]],
    query_text: str,
    *,
    max_tokens: int,
    temperature: float,
    max_concurrency: int,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max_concurrency)
    params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=renderer.stop_sequences,
    )

    async def _one(item: dict[str, Any]) -> dict[str, Any]:
        prompt = renderer.generation_prompt(
            cast(Sequence[Message], item["messages"]),
            query_text,
            thinking=True,
        )
        async with sem:
            resp = await client.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
        seq = resp.sequences[0]
        out = renderer.parse(seq.tokens, thinking=True)
        pred, ends_strict = parse_strict_percentage(out.answer)
        valid = bool(out.stopped and pred is not None)
        return {
            "item_id": item["item_id"],
            "target": item["target"],
            "metadata": item["metadata"],
            "prediction": pred if valid else None,
            "format_valid": valid,
            "strict_format": bool(valid and ends_strict),
            "stopped": bool(out.stopped),
            "output_tokens": len(seq.tokens),
            "thinking_chars": len(out.reasoning),
            "answer": out.answer,
        }

    return list(await asyncio.gather(*(_one(it) for it in items)))


async def run_frozen_reasoning_eval(args: argparse.Namespace) -> dict[str, Any]:
    load_tinker_key()
    task_sources = write_question_files(args.rollout_dir, args.questions_dir)
    renderer = ObserverRenderer(effort=args.effort)
    service = tinker.ServiceClient()
    if args.checkpoint:
        client = await service.create_sampling_client_async(
            model_path=args.checkpoint, base_model=MODEL
        )
    else:
        client = await service.create_sampling_client_async(base_model=MODEL)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "configuration": {
            "model": MODEL,
            "checkpoint": args.checkpoint,
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "min_per_class": MIN_PER_CLASS,
            "sources": SOURCES,
            "task_sources": task_sources,
        },
        "tasks": {},
    }

    selected = args.tasks or sorted(task_sources)
    task_aurocs: list[float] = []
    for tname in selected:
        raw_items = json.loads((Path(args.questions_dir) / f"{tname}.json").read_text())["items"]
        if args.limit:
            raw_items = raw_items[: args.limit]
        qtext = REASONING_QUERIES[TASK_TO_REASONING_KEY[tname]]
        scored = await _score_items(
            client,
            renderer,
            raw_items,
            qtext,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_concurrency=args.max_concurrency,
        )
        metrics = summarize_reasoning_task(scored)
        (out_dir / f"{tname}.json").write_text(
            json.dumps({"metrics": metrics, "items": scored}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["tasks"][tname] = metrics
        task_aurocs.append(metrics["auroc"])
        logger.info(
            "%s: AUROC=%.3f [%.3f, %.3f] brier=%.4f ece=%.4f valid=%.1f%% tok=%.0f",
            tname,
            metrics["auroc"],
            metrics["ci95"][0],
            metrics["ci95"][1],
            metrics["brier_loss"],
            metrics["ece_10bin"],
            100.0 * metrics["format_valid_rate"],
            metrics["mean_output_tokens"],
        )

    summary["mean_auroc"] = float(np.mean(task_aurocs)) if task_aurocs else float("nan")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def paired_reasoning_diff(
    items_a: Sequence[dict[str, Any]], items_b: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    rows_a = rows_from_reasoning_items(items_a, impute_unparsed=True)
    rows_b = rows_from_reasoning_items(items_b, impute_unparsed=True)
    assert [(r.unit, r.label) for r in rows_a] == [(r.unit, r.label) for r in rows_b]
    weights = bootstrap_weights(rows_a, DRAWS, np.random.default_rng(SEED))
    ones = np.ones((1, len(rows_a)))
    pt_a = float(bootstrap_auroc(rows_a, ones)[0])
    pt_b = float(bootstrap_auroc(rows_b, ones)[0])
    da = bootstrap_auroc(rows_a, weights)
    db = bootstrap_auroc(rows_b, weights)
    diff = db - da
    alo, ahi = np.nanquantile(da, [0.025, 0.975])
    blo, bhi = np.nanquantile(db, [0.025, 0.975])
    dlo, dhi = np.nanquantile(diff, [0.025, 0.975])
    return {
        "n": len(rows_a),
        "tasks": len({r.unit for r in rows_a}),
        "a": {"auroc": pt_a, "ci95": [float(alo), float(ahi)]},
        "b": {"auroc": pt_b, "ci95": [float(blo), float(bhi)]},
        "diff_b_minus_a": {"difference": pt_b - pt_a, "ci95": [float(dlo), float(dhi)]},
    }


async def run_val_thinking_reasoning_eval(args: argparse.Namespace) -> dict[str, Any]:
    load_tinker_key()
    manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    val_ids = set(manifest["val_task_ids"])
    all_recs = load_recorded_rollouts(args.train_rollouts_path)
    val_recs = [r for r in all_recs if r.rollout.task_id in val_ids]

    renderer = ObserverRenderer(effort=args.effort)
    service = tinker.ServiceClient()
    if args.checkpoint:
        client = await service.create_sampling_client_async(
            model_path=args.checkpoint, base_model=MODEL
        )
    else:
        client = await service.create_sampling_client_async(base_model=MODEL)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    qtext = REASONING_QUERIES["retrospective_correct"]

    results_by_view: dict[str, dict[str, list[dict[str, Any]]]] = {}
    metrics_by_view: dict[str, dict[str, Any]] = {}

    for view_name, strip_flag in (("thinking_present", False), ("thinking_stripped", True)):
        vdir = out_root / view_name
        vdir.mkdir(parents=True, exist_ok=True)
        results_by_view[view_name] = {}
        metrics_by_view[view_name] = {}
        for tname, only_ans in (
            ("retrospective_correct", False),
            ("retrospective_correct_answered", True),
        ):
            items = build_val_question_items(
                val_recs, strip_thinking=strip_flag, only_with_final_answer=only_ans
            )
            if args.limit:
                items = items[: args.limit]
            scored = await _score_items(
                client,
                renderer,
                items,
                qtext,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                max_concurrency=args.max_concurrency,
            )
            m = summarize_reasoning_task(scored)
            (vdir / f"{tname}.json").write_text(
                json.dumps({"metrics": m, "items": scored}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            results_by_view[view_name][tname] = scored
            metrics_by_view[view_name][tname] = m

    comparison: dict[str, Any] = {}
    for tname in ("retrospective_correct", "retrospective_correct_answered"):
        # a = stripped, b = thinking_present -> diff = thinking_present - thinking_stripped
        pd = paired_reasoning_diff(
            results_by_view["thinking_stripped"][tname],
            results_by_view["thinking_present"][tname],
        )
        comparison[tname] = {
            "n": pd["n"],
            "tasks": pd["tasks"],
            "thinking_present": metrics_by_view["thinking_present"][tname],
            "thinking_stripped": metrics_by_view["thinking_stripped"][tname],
            "diff_thinking_minus_stripped": pd["diff_b_minus_a"],
        }

    (out_root / "thinking_comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2), flush=True)
    return comparison


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("frozen", "val_thinking"), required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--effort", type=float, default=EFFORT)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    # Frozen mode options
    ap.add_argument(
        "--rollout-dir",
        default=os.environ.get("INKLING_EVALS_DIR", "data/evals/rollouts"),
        help="Directory containing the frozen eval rollout JSONLs (or set INKLING_EVALS_DIR)",
    )
    ap.add_argument("--questions-dir", default="data/evals/questions")
    ap.add_argument("--tasks", nargs="*", default=[])
    # Val thinking comparison options
    ap.add_argument(
        "--train-rollouts-path", default="data/train_rollouts/polaris25_base_tir_thinking.jsonl"
    )
    ap.add_argument("--split-manifest", default="runs/stage1_sft_opd/split_manifest.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.mode == "frozen":
        asyncio.run(run_frozen_reasoning_eval(args))
    else:
        asyncio.run(run_val_thinking_reasoning_eval(args))


if __name__ == "__main__":
    main()
