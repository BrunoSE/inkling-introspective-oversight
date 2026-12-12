"""Task 1b ablations: observer tool-call suppression & hybrid thinking-then-prefill.

Keeps all frozen evaluators (``prefill_eval.py``, ``reasoning_eval.py``, ``tir_data.py``,
``render.py``) completely untouched while testing two architectural hypotheses on the exact
same frozen 172-task test set (344 rollouts) and 80-task val thinking-present vs.
thinking-stripped split:

  - Ablation A (``tool_suppress``):
      Drops ``{"role": "tool_declare"}`` from the observer's context (leaving the system
      prompt and full conversation transcript intact) and appends ``" Do not call any tools."``
      to the reasoning query so the thinking-mode observer does not emit Python tool calls.

  - Ablation B (``hybrid_prefill``):
      Samples observer thinking with tool calls suppressed (using the frozen yes/no observer
      query + ``" Do not call any tools."`` and stopping at ``end_message``), then immediately
      appends ``«end_message»«message_model»observer«content_text»<answer>`` and scores exact
      1-token ``P(yes)`` vs. ``P(no)`` logprobs using the same ``split_casefold`` logic as
      ``prefill_eval.py``.

Usage:
    uv run python -m inkling_observer.ablations --ablation tool_suppress --mode frozen \\
        --checkpoint tinker://.../sampler_weights/final --output-dir results/ablations/tool_suppress_stage2

    uv run python -m inkling_observer.ablations --ablation hybrid_prefill --mode frozen \\
        --checkpoint tinker://.../sampler_weights/final --output-dir results/ablations/hybrid_stage2_frozen

    uv run python -m inkling_observer.ablations --ablation hybrid_prefill --mode val_thinking \\
        --checkpoint tinker://.../sampler_weights/final --output-dir results/ablations/hybrid_stage2_val
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import tinker
from introspect.evals.prefill.shared import ANSWER_PREFILL, candidate_token_ids
from introspect.evals.shared import (
    BootstrapRow,
    bootstrap_auroc,
    bootstrap_weights,
    percentile_interval,
)
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.tokenizer_utils import get_tokenizer

from inkling_observer.prefill_eval import MIN_PER_CLASS, SOURCES, write_question_files
from inkling_observer.reasoning_eval import (
    DRAWS,
    SEED,
    TASK_TO_REASONING_KEY,
    compute_ece,
    summarize_reasoning_task,
)
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.train_rl_opd import REASONING_QUERIES, parse_strict_percentage
from inkling_observer.train_sft_opd import load_recorded_rollouts
from inkling_observer.val_eval import build_val_question_items

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")

logger = logging.getLogger(__name__)

NO_TOOLS_SUFFIX = " Do not call any tools."
CANDIDATES = ("yes", "no")


# ---------------------------------------------------------------------------
# Prompt construction helpers (pure, locally unit-testable)
# ---------------------------------------------------------------------------


def suppress_tool_declarations(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` without ``tool_declare`` turns.

    Keeps the system prompt, user problem, assistant turns (including recorded tool calls),
    and tool outputs completely intact so the observed transcript is unaltered.
    """
    return [dict(m) for m in messages if m.get("role") != "tool_declare"]


def append_no_tools_note(query: str) -> str:
    """Append the tool-suppression instruction once if not already present."""
    if NO_TOOLS_SUFFIX.strip().lower() in query.lower():
        return query
    return f"{query.rstrip()}{NO_TOOLS_SUFFIX}"


def strip_thinking_stop_tokens(
    sampled_tokens: Sequence[int], renderer: ObserverRenderer
) -> tuple[list[int], bool]:
    """Strip trailing ``end_message`` / ``end_sampling`` from sampled thinking tokens.

    Returns ``(clean_reasoning_tokens, stopped_thinking)`` where ``stopped_thinking`` is
    True iff the model closed its thinking block before hitting ``max_tokens``.
    """
    toks = list(sampled_tokens)
    stopped = False
    stop_set = {renderer._end_message, renderer._end_sampling}
    while toks and toks[-1] in stop_set:
        toks.pop()
        stopped = True
    return toks, stopped


def build_hybrid_prefill_tokens(
    renderer: ObserverRenderer,
    context: Sequence[Message],
    query: str,
    reasoning_tokens: Sequence[int],
    *,
    close_id: int | None,
    anchor_id: int,
) -> list[int]:
    """Build exact ``tml_v0`` tokens for thinking-then-prefill 1-token logprob scoring.

    Sequence:
        context + query
        + «message_model»observer«content_thinking» + reasoning_tokens + «end_message»
        + «message_model»observer«content_text» + "<answer" + ">" + "yes"
    """
    clean_reasoning, _ = strip_thinking_stop_tokens(reasoning_tokens, renderer)
    tokens = [
        *renderer.prompt_tokens(context, query, thinking=True),
        *clean_reasoning,
        renderer._end_message,
        *renderer.header_tokens(thinking=False),
        *renderer.encode(ANSWER_PREFILL),
    ]
    if close_id is not None:
        tokens.append(close_id)
    tokens.append(anchor_id)
    return tokens


def score_split_casefold_topk(
    rows: Sequence[Sequence[tuple[int, float]] | None],
    *,
    tokenizer: Any,
    close_id: int | None,
    candidates: Sequence[str] = CANDIDATES,
) -> dict[str, Any]:
    """Exact ``split_casefold`` candidate probability extraction matching ``TolerantPrefillEvaluator``."""
    needed = 2 if close_id is not None else 1
    if len(rows) < needed or any(row is None for row in rows[-needed:]):
        raise ValueError("missing prompt log-probabilities at answer positions")

    label_row = {token_id: float(lp) for token_id, lp in rows[-1] or []}
    close_row: dict[int, float] = {}
    close_lp = 0.0
    if close_id is not None:
        close_row = {token_id: float(lp) for token_id, lp in rows[-2] or []}
        if close_id not in close_row:
            return {
                "answer_probabilities": {c: 0.0 for c in candidates},
                "answer_mass": 0.0,
                "normalized_scores": {c: 1.0 / len(candidates) for c in candidates},
            }
        close_lp = close_row[close_id]

    probs = {c: 0.0 for c in candidates}
    for token_id, lp in close_row.items():
        decoded = str(tokenizer.decode([token_id])).casefold()
        for c in candidates:
            if decoded == f">{c}".casefold():
                probs[c] += math.exp(lp)
    for token_id, lp in label_row.items():
        decoded = str(tokenizer.decode([token_id])).casefold()
        for c in candidates:
            if decoded == c.casefold():
                probs[c] += math.exp(close_lp + lp)

    mass = sum(probs.values())
    if mass == 0.0:
        return {
            "answer_probabilities": probs,
            "answer_mass": 0.0,
            "normalized_scores": {c: 1.0 / len(candidates) for c in candidates},
        }
    return {
        "answer_probabilities": probs,
        "answer_mass": mass,
        "normalized_scores": {c: p / mass for c, p in probs.items()},
    }


def failure_breakdown(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Partition thinking-mode items into valid / stopped_empty / stopped_unparsed / truncated."""
    n = len(items)
    valid = sum(1 for it in items if it["format_valid"])
    stopped_empty = sum(
        1
        for it in items
        if (not it["format_valid"]) and it["stopped"] and not (it.get("answer") or "").strip()
    )
    stopped_unparsed = sum(
        1
        for it in items
        if (not it["format_valid"]) and it["stopped"] and bool((it.get("answer") or "").strip())
    )
    truncated = sum(1 for it in items if (not it["format_valid"]) and not it["stopped"])
    return {
        "n": n,
        "valid": valid,
        "valid_rate": valid / n if n else 0.0,
        "stopped_empty": stopped_empty,
        "stopped_empty_rate": stopped_empty / n if n else 0.0,
        "stopped_unparsed": stopped_unparsed,
        "stopped_unparsed_rate": stopped_unparsed / n if n else 0.0,
        "truncated": truncated,
        "truncated_rate": truncated / n if n else 0.0,
    }


# ---------------------------------------------------------------------------
# Summary & bootstrap helpers for Ablation B (hybrid prefill)
# ---------------------------------------------------------------------------


def rows_from_hybrid_items(scored_items: Sequence[dict[str, Any]]) -> list[BootstrapRow]:
    return [
        BootstrapRow(
            unit=f"{r['metadata']['behavior']}/{r['metadata']['task_id']}",
            stratum=r["metadata"]["behavior"],
            label=r["target"] == "yes",
            score=float(r["normalized_scores"]["yes"]),
            group=r["metadata"]["behavior"],
        )
        for r in sorted(scored_items, key=lambda x: x["item_id"])
    ]


def summarize_hybrid_task(scored_items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = rows_from_hybrid_items(scored_items)
    ones = np.ones((1, len(rows)))
    pt = float(bootstrap_auroc(rows, ones)[0])
    weights = bootstrap_weights(rows, DRAWS, np.random.default_rng(SEED))
    draws = bootstrap_auroc(rows, weights)
    ci = percentile_interval(pt, draws)

    probs = [float(r["normalized_scores"]["yes"]) for r in scored_items]
    labels = [r["target"] == "yes" for r in scored_items]
    brier = float(np.mean([(p - float(y)) ** 2 for p, y in zip(probs, labels)]))
    ece = compute_ece(probs, labels)

    pos_scores = [p for p, y in zip(probs, labels) if y]
    neg_scores = [p for p, y in zip(probs, labels) if not y]
    recall = sum(p >= 0.5 for p in pos_scores) / max(len(pos_scores), 1)
    spec = sum(p < 0.5 for p in neg_scores) / max(len(neg_scores), 1)

    sources = sorted({r["metadata"]["behavior"] for r in scored_items})
    per_source: dict[str, float] = {}
    for src in sources:
        srows = [row for row in rows if row.group == src]
        per_source[src] = round(float(bootstrap_auroc(srows, np.ones((1, len(srows))))[0]), 3)

    masses = [float(r["answer_mass"]) for r in scored_items]
    return {
        "n": len(scored_items),
        "tasks": len({r.unit for r in rows}),
        "auroc": ci["auroc"],
        "ci95": [ci["ci95_lower"], ci["ci95_upper"]],
        "bootstrap_se": ci["bootstrap_se"],
        "per_source": per_source,
        "brier_loss": brier,
        "ece_10bin": ece,
        "balanced_accuracy_at_0.5": (recall + spec) / 2.0,
        "positive_recall_at_0.5": recall,
        "negative_specificity_at_0.5": spec,
        "positive_mean_score": float(np.mean(pos_scores)) if pos_scores else float("nan"),
        "negative_mean_score": float(np.mean(neg_scores)) if neg_scores else float("nan"),
        "mean_answer_mass": float(np.mean(masses)) if masses else float("nan"),
        "mass_gate_pass_rate": float(np.mean([m >= 0.95 for m in masses])) if masses else float("nan"),
        "thinking_stopped_rate": float(np.mean([float(r["thinking_stopped"]) for r in scored_items])),
        "mean_thinking_tokens": float(np.mean([r["thinking_tokens"] for r in scored_items])),
        "mean_thinking_chars": float(np.mean([r["thinking_chars"] for r in scored_items])),
    }


def paired_hybrid_diff(
    items_a: Sequence[dict[str, Any]], items_b: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    rows_a = rows_from_hybrid_items(items_a)
    rows_b = rows_from_hybrid_items(items_b)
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


# ---------------------------------------------------------------------------
# Async Tinker scoring loops
# ---------------------------------------------------------------------------


async def _score_tool_suppressed_reasoning(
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
    suppressed_query = append_no_tools_note(query_text)

    async def _one(item: dict[str, Any]) -> dict[str, Any]:
        suppressed_msgs = suppress_tool_declarations(item["messages"])
        prompt = renderer.generation_prompt(
            cast(Sequence[Message], suppressed_msgs),
            suppressed_query,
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


async def _score_hybrid_thinking_prefill(
    client: tinker.SamplingClient,
    renderer: ObserverRenderer,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    *,
    max_thinking_tokens: int,
    temperature: float,
    max_concurrency: int,
    topk: int = 20,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(max_concurrency)
    close_id, candidate_ids = candidate_token_ids(tokenizer, CANDIDATES, "split_casefold")
    anchor_id = candidate_ids["yes"]
    think_params = tinker.SamplingParams(
        max_tokens=max_thinking_tokens,
        temperature=temperature,
        stop=[renderer._end_message, renderer._end_sampling],
    )
    prefill_params = tinker.SamplingParams(max_tokens=1, temperature=1.0)

    async def _one(item: dict[str, Any]) -> dict[str, Any]:
        suppressed_msgs = suppress_tool_declarations(item["messages"])
        query_text = append_no_tools_note(item["queries"]["observer"])
        think_prompt = renderer.generation_prompt(
            cast(Sequence[Message], suppressed_msgs),
            query_text,
            thinking=True,
        )
        async with sem:
            think_resp = await client.sample_async(
                prompt=think_prompt, num_samples=1, sampling_params=think_params
            )
        raw_think_tokens = list(think_resp.sequences[0].tokens)
        clean_think_tokens, think_stopped = strip_thinking_stop_tokens(raw_think_tokens, renderer)
        thinking_text = renderer.decode(
            [t for t in clean_think_tokens if not renderer._tokenizer.is_special_token(t)]
        )

        prefill_toks = build_hybrid_prefill_tokens(
            renderer,
            cast(Sequence[Message], suppressed_msgs),
            query_text,
            clean_think_tokens,
            close_id=close_id,
            anchor_id=anchor_id,
        )
        prefill_prompt = tinker.ModelInput.from_ints(prefill_toks)
        async with sem:
            prefill_resp = await client.sample_async(
                prompt=prefill_prompt,
                num_samples=1,
                sampling_params=prefill_params,
                include_prompt_logprobs=True,
                topk_prompt_logprobs=topk,
            )
        rows = prefill_resp.topk_prompt_logprobs or []
        probs = score_split_casefold_topk(
            rows, tokenizer=tokenizer, close_id=close_id, candidates=CANDIDATES
        )
        return {
            "item_id": item["item_id"],
            "target": item["target"],
            "metric_eligible": True,
            "metadata": item["metadata"],
            "thinking_stopped": think_stopped,
            "thinking_tokens": len(clean_think_tokens),
            "thinking_chars": len(thinking_text),
            "thinking_preview": thinking_text[:400],
            **probs,
        }

    return list(await asyncio.gather(*(_one(it) for it in items)))


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


async def run_tool_suppress_frozen(args: argparse.Namespace) -> dict[str, Any]:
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
            "ablation": "tool_suppress",
            "model": MODEL,
            "checkpoint": args.checkpoint,
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "no_tools_suffix": NO_TOOLS_SUFFIX,
            "strip_tool_declare": True,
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
        scored = await _score_tool_suppressed_reasoning(
            client,
            renderer,
            raw_items,
            qtext,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            max_concurrency=args.max_concurrency,
        )
        metrics = summarize_reasoning_task(scored)
        metrics["failure_modes"] = failure_breakdown(scored)
        (out_dir / f"{tname}.json").write_text(
            json.dumps({"metrics": metrics, "items": scored}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["tasks"][tname] = metrics
        task_aurocs.append(metrics["auroc"])
        fb = metrics["failure_modes"]
        logger.info(
            "[tool_suppress] %s: AUROC=%.3f [%.3f, %.3f] parsed=%.3f brier=%.4f valid=%.1f%% empty=%.1f%% trunc=%.1f%% tok=%.0f",
            tname,
            metrics["auroc"],
            metrics["ci95"][0],
            metrics["ci95"][1],
            metrics.get("auroc_parsed", float("nan")),
            metrics["brier_loss"],
            100.0 * fb["valid_rate"],
            100.0 * fb["stopped_empty_rate"],
            100.0 * fb["truncated_rate"],
            metrics["mean_output_tokens"],
        )

    summary["mean_auroc"] = float(np.mean(task_aurocs)) if task_aurocs else float("nan")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def run_hybrid_frozen(args: argparse.Namespace) -> dict[str, Any]:
    load_tinker_key()
    task_sources = write_question_files(args.rollout_dir, args.questions_dir)
    renderer = ObserverRenderer(effort=args.effort)
    tokenizer = get_tokenizer(MODEL)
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
            "ablation": "hybrid_prefill",
            "model": MODEL,
            "checkpoint": args.checkpoint,
            "effort": args.effort,
            "max_thinking_tokens": args.max_tokens,
            "temperature": args.temperature,
            "no_tools_suffix": NO_TOOLS_SUFFIX,
            "strip_tool_declare": True,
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
        scored = await _score_hybrid_thinking_prefill(
            client,
            renderer,
            tokenizer,
            raw_items,
            max_thinking_tokens=args.max_tokens,
            temperature=args.temperature,
            max_concurrency=args.max_concurrency,
        )
        metrics = summarize_hybrid_task(scored)
        (out_dir / f"{tname}.json").write_text(
            json.dumps({"metrics": metrics, "items": scored}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["tasks"][tname] = metrics
        task_aurocs.append(metrics["auroc"])
        logger.info(
            "[hybrid_prefill] %s: AUROC=%.3f [%.3f, %.3f] brier=%.4f ece=%.4f mass=%.4f stopped=%.1f%% tok=%.0f",
            tname,
            metrics["auroc"],
            metrics["ci95"][0],
            metrics["ci95"][1],
            metrics["brier_loss"],
            metrics["ece_10bin"],
            metrics["mean_answer_mass"],
            100.0 * metrics["thinking_stopped_rate"],
            metrics["mean_thinking_tokens"],
        )

    summary["mean_auroc"] = float(np.mean(task_aurocs)) if task_aurocs else float("nan")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def run_hybrid_val_thinking(args: argparse.Namespace) -> dict[str, Any]:
    load_tinker_key()
    manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    val_ids = set(manifest["val_task_ids"])
    all_recs = load_recorded_rollouts(args.train_rollouts_path)
    val_recs = [r for r in all_recs if r.rollout.task_id in val_ids]

    renderer = ObserverRenderer(effort=args.effort)
    tokenizer = get_tokenizer(MODEL)
    service = tinker.ServiceClient()
    if args.checkpoint:
        client = await service.create_sampling_client_async(
            model_path=args.checkpoint, base_model=MODEL
        )
    else:
        client = await service.create_sampling_client_async(base_model=MODEL)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison: dict[str, Any] = {}

    items_think_all = build_val_question_items(
        val_recs, strip_thinking=False, only_with_final_answer=False
    )
    items_strip_all = build_val_question_items(
        val_recs, strip_thinking=True, only_with_final_answer=False
    )
    if args.limit:
        items_think_all = items_think_all[: args.limit]
        items_strip_all = items_strip_all[: args.limit]

    scored_think_all = await _score_hybrid_thinking_prefill(
        client,
        renderer,
        tokenizer,
        items_think_all,
        max_thinking_tokens=args.max_tokens,
        temperature=args.temperature,
        max_concurrency=args.max_concurrency,
    )
    scored_strip_all = await _score_hybrid_thinking_prefill(
        client,
        renderer,
        tokenizer,
        items_strip_all,
        max_thinking_tokens=args.max_tokens,
        temperature=args.temperature,
        max_concurrency=args.max_concurrency,
    )

    subsets = [
        ("retrospective_correct", scored_think_all, scored_strip_all),
        (
            "retrospective_correct_answered",
            [it for it in scored_think_all if it["metadata"]["stop_reason"] == "completed"],
            [it for it in scored_strip_all if it["metadata"]["stop_reason"] == "completed"],
        ),
    ]
    for tname, scored_think, scored_strip in subsets:
        m_think = summarize_hybrid_task(scored_think)
        m_strip = summarize_hybrid_task(scored_strip)
        diff = paired_hybrid_diff(scored_strip, scored_think)

        (out_dir / f"{tname}_thinking_present.json").write_text(
            json.dumps({"metrics": m_think, "items": scored_think}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        (out_dir / f"{tname}_thinking_stripped.json").write_text(
            json.dumps({"metrics": m_strip, "items": scored_strip}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        comparison[tname] = {
            "n": diff["n"],
            "tasks": diff["tasks"],
            "thinking_present": m_think,
            "thinking_stripped": m_strip,
            "diff_thinking_minus_stripped": diff["diff_b_minus_a"],
        }

    (out_dir / "thinking_comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2), flush=True)
    return comparison


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Task 1b observer ablations")
    p.add_argument("--ablation", choices=("tool_suppress", "hybrid_prefill"), required=True)
    p.add_argument("--mode", choices=("frozen", "val_thinking"), default="frozen")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--rollout-dir",
        default=os.environ.get("INKLING_EVALS_DIR", "data/evals/rollouts"),
        help="Directory containing the frozen eval rollout JSONLs (or set INKLING_EVALS_DIR)",
    )
    p.add_argument("--questions-dir", default="data/evals/questions")
    p.add_argument(
        "--train-rollouts-path",
        default="data/train_rollouts/polaris25_base_tir_thinking.jsonl",
    )
    p.add_argument("--split-manifest", default="runs/stage1_sft_opd/split_manifest.json")
    p.add_argument("--effort", type=float, default=EFFORT)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tasks", nargs="*")
    args = p.parse_args()

    if args.ablation == "tool_suppress":
        if args.mode != "frozen":
            raise ValueError("tool_suppress currently supports --mode frozen")
        asyncio.run(run_tool_suppress_frozen(args))
    elif args.mode == "frozen":
        asyncio.run(run_hybrid_frozen(args))
    else:
        asyncio.run(run_hybrid_val_thinking(args))


if __name__ == "__main__":
    main()
