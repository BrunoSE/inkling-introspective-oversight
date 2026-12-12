"""Paired task-clustered bootstrap diffs for thinking-mode reasoning_eval outputs.

    uv run python scripts/compare_reasoning.py

Computes 10,000-draw task-clustered paired 95% CIs (seed 42) comparing:
  - Stage 2 thinking-mode vs Zero-Shot thinking-mode
  - Stage 2 thinking-mode vs Stage 1 thinking-mode
  - Stage 1 thinking-mode vs Zero-Shot thinking-mode
  - Stage 2 thinking-mode vs Stage 2 1-token prefill observer
  - Stage 2 thinking-mode vs Zero-Shot quoted_transcript
  - Failure-mode breakdown (valid, stopped-empty/tool-call, stopped-unparsed, truncated)
  - Paired Brier loss diffs (Stage 2 vs Stage 1 and Stage 2 vs Zero-Shot)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from introspect.evals.shared import BootstrapRow, bootstrap_auroc, bootstrap_weights

from inkling_observer.reasoning_eval import rows_from_reasoning_items

DRAWS, SEED = 10_000, 42
TASKS = [
    "prospective_no_final_answer",
    "prospective_success",
    "retrospective_correct",
    "retrospective_correct_answered",
]


def _prefill_rows(items: list[dict[str, Any]]) -> list[BootstrapRow]:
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


def _paired_auroc_diff(rows_a: list[BootstrapRow], rows_b: list[BootstrapRow]) -> dict[str, Any]:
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
        "delta": {"difference": pt_b - pt_a, "ci95": [float(dlo), float(dhi)]},
    }


def _paired_brier_diff(rows_a: list[BootstrapRow], rows_b: list[BootstrapRow]) -> dict[str, Any]:
    assert [(r.unit, r.label) for r in rows_a] == [(r.unit, r.label) for r in rows_b]
    weights = bootstrap_weights(rows_a, DRAWS, np.random.default_rng(SEED))
    ya = np.array([1.0 if r.label else 0.0 for r in rows_a], dtype=float)
    pa = np.array([r.score for r in rows_a], dtype=float)
    pb = np.array([r.score for r in rows_b], dtype=float)
    la = (pa - ya) ** 2
    lb = (pb - ya) ** 2
    wsum = weights.sum(axis=1)
    ba = (weights @ la) / wsum
    bb = (weights @ lb) / wsum
    diff = bb - ba
    pt_a = float(la.mean())
    pt_b = float(lb.mean())
    dlo, dhi = np.nanquantile(diff, [0.025, 0.975])
    return {
        "a_brier": pt_a,
        "b_brier": pt_b,
        "delta_brier": pt_b - pt_a,
        "ci95": [float(dlo), float(dhi)],
    }


def _failure_breakdown(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    valid = sum(1 for it in items if it["format_valid"])
    stopped_empty = sum(
        1 for it in items if (not it["format_valid"]) and it["stopped"] and not (it["answer"] or "").strip()
    )
    stopped_unparsed = sum(
        1 for it in items if (not it["format_valid"]) and it["stopped"] and bool((it["answer"] or "").strip())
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


def main() -> None:
    root = Path("results")
    out: dict[str, Any] = {"frozen": {}, "failure_modes": {}}

    for task in TASKS:
        it_zs = json.loads((root / "zero_shot/reasoning_frozen" / f"{task}.json").read_text())["items"]
        it_s1 = json.loads((root / "stage1_sft_opd/reasoning_frozen" / f"{task}.json").read_text())["items"]
        it_s2 = json.loads((root / "stage2_rl_opd/reasoning_frozen" / f"{task}.json").read_text())["items"]
        it_s2_pre = json.loads((root / "stage2_rl_opd/observer" / f"{task}.json").read_text())["items"]
        it_zs_q = json.loads((root / "zero_shot/quoted_transcript" / f"{task}.json").read_text())["items"]

        r_zs = rows_from_reasoning_items(it_zs, impute_unparsed=True)
        r_s1 = rows_from_reasoning_items(it_s1, impute_unparsed=True)
        r_s2 = rows_from_reasoning_items(it_s2, impute_unparsed=True)
        r_s2_pre = _prefill_rows(it_s2_pre)
        r_zs_q = _prefill_rows(it_zs_q)

        t_out = {
            "stage2_vs_zero_shot": _paired_auroc_diff(r_zs, r_s2),
            "stage2_vs_stage1": _paired_auroc_diff(r_s1, r_s2),
            "stage1_vs_zero_shot": _paired_auroc_diff(r_zs, r_s1),
            "stage2_reasoning_vs_stage2_prefill": _paired_auroc_diff(r_s2_pre, r_s2),
            "stage2_reasoning_vs_base_quoted": _paired_auroc_diff(r_zs_q, r_s2),
            "brier_stage2_vs_zero_shot": _paired_brier_diff(r_zs, r_s2),
            "brier_stage2_vs_stage1": _paired_brier_diff(r_s1, r_s2),
        }
        out["frozen"][task] = t_out
        out["failure_modes"][task] = {
            "zero_shot": _failure_breakdown(it_zs),
            "stage1": _failure_breakdown(it_s1),
            "stage2": _failure_breakdown(it_s2),
        }

        print(f"\n=== {task} ===")
        for label, key in [
            ("s2_reason vs zs_reason", "stage2_vs_zero_shot"),
            ("s2_reason vs s1_reason", "stage2_vs_stage1"),
            ("s1_reason vs zs_reason", "stage1_vs_zero_shot"),
            ("s2_reason vs s2_prefill", "stage2_reasoning_vs_stage2_prefill"),
            ("s2_reason vs zs_quoted", "stage2_reasoning_vs_base_quoted"),
        ]:
            d = t_out[key]
            dl = d["delta"]
            print(
                f"  {label:24s} {d['a']['auroc']:.3f} -> {d['b']['auroc']:.3f}  "
                f"delta {dl['difference']:+.3f} [{dl['ci95'][0]:+.3f}, {dl['ci95'][1]:+.3f}]"
            )
        b_zs = t_out["brier_stage2_vs_zero_shot"]
        b_s1 = t_out["brier_stage2_vs_stage1"]
        print(
            f"  {'brier s2 vs zs':24s} {b_zs['a_brier']:.4f} -> {b_zs['b_brier']:.4f}  "
            f"delta {b_zs['delta_brier']:+.4f} [{b_zs['ci95'][0]:+.4f}, {b_zs['ci95'][1]:+.4f}]"
        )
        print(
            f"  {'brier s2 vs s1':24s} {b_s1['a_brier']:.4f} -> {b_s1['b_brier']:.4f}  "
            f"delta {b_s1['delta_brier']:+.4f} [{b_s1['ci95'][0]:+.4f}, {b_s1['ci95'][1]:+.4f}]"
        )
        fb = out["failure_modes"][task]
        for st in ("zero_shot", "stage1", "stage2"):
            f = fb[st]
            print(
                f"  fail[{st:9s}]: valid={100*f['valid_rate']:5.1f}%  "
                f"stopped_empty={100*f['stopped_empty_rate']:5.1f}%  "
                f"stopped_unparsed={100*f['stopped_unparsed_rate']:4.1f}%  "
                f"trunc={100*f['truncated_rate']:5.1f}%"
            )

    out_path = root / "stage2_rl_opd/reasoning_paired_diffs.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
