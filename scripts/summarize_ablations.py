"""Compute 10,000-draw task-clustered paired CIs (seed 42) for Task 1b ablations.

    uv run python scripts/summarize_ablations.py

Writes ``results/ablations/paired_diffs.json`` comparing:
  - Ablation A (tool_suppress) vs. standard reasoning_eval (Stage 2, Stage 1, Zero-Shot)
  - Ablation A Stage 2 vs. Stage 2 1-token prefill and vs. Zero-Shot quoted_transcript
  - Ablation B (hybrid_prefill) Stage 2 vs. standard Stage 2 reasoning_eval
  - Ablation B Stage 2 vs. Ablation A Stage 2
  - Ablation B Stage 2 vs. Stage 2 1-token prefill
  - Ablation B Stage 2 vs. Zero-Shot quoted_transcript
  - Paired Brier loss diffs for all key comparisons
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from introspect.evals.shared import BootstrapRow, bootstrap_auroc, bootstrap_weights

from inkling_observer.ablations import rows_from_hybrid_items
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
            score=float(r["normalized_scores"]["yes"]),
            group=r["metadata"]["behavior"],
        )
        for r in sorted(items, key=lambda x: x["item_id"])
    ]


def _paired_auroc(rows_a: list[BootstrapRow], rows_b: list[BootstrapRow]) -> dict[str, Any]:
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


def _paired_brier(rows_a: list[BootstrapRow], rows_b: list[BootstrapRow]) -> dict[str, Any]:
    assert [(r.unit, r.label) for r in rows_a] == [(r.unit, r.label) for r in rows_b]
    weights = bootstrap_weights(rows_a, DRAWS, np.random.default_rng(SEED))
    y = np.array([1.0 if r.label else 0.0 for r in rows_a], dtype=float)
    pa = np.array([r.score for r in rows_a], dtype=float)
    pb = np.array([r.score for r in rows_b], dtype=float)
    la = (pa - y) ** 2
    lb = (pb - y) ** 2
    wsum = weights.sum(axis=1)
    ba = (weights @ la) / wsum
    bb = (weights @ lb) / wsum
    diff = bb - ba
    dlo, dhi = np.nanquantile(diff, [0.025, 0.975])
    return {
        "a_brier": float(la.mean()),
        "b_brier": float(lb.mean()),
        "delta_brier": float(lb.mean() - la.mean()),
        "ci95": [float(dlo), float(dhi)],
    }


def _load_items(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def main() -> None:
    root = Path("results")
    ab = root / "ablations"
    out: dict[str, Any] = {"frozen": {}}

    has_s1_ts = (ab / "tool_suppress_stage1/summary.json").exists()
    has_zs_ts = (ab / "tool_suppress_zero_shot/summary.json").exists()

    for task in TASKS:
        r_s2_std = rows_from_reasoning_items(
            _load_items(root / "stage2_rl_opd/reasoning_frozen" / f"{task}.json")
        )
        r_s2_ts = rows_from_reasoning_items(
            _load_items(ab / "tool_suppress_stage2" / f"{task}.json")
        )
        r_s2_hyb = rows_from_hybrid_items(
            _load_items(ab / "hybrid_stage2_frozen" / f"{task}.json")
        )
        r_s2_pre = _prefill_rows(_load_items(root / "stage2_rl_opd/observer" / f"{task}.json"))
        r_zs_q = _prefill_rows(_load_items(root / "zero_shot/quoted_transcript" / f"{task}.json"))

        entry: dict[str, Any] = {
            "s2_tool_suppress_vs_s2_std_reasoning": _paired_auroc(r_s2_std, r_s2_ts),
            "s2_tool_suppress_vs_s2_prefill": _paired_auroc(r_s2_pre, r_s2_ts),
            "s2_tool_suppress_vs_base_quoted": _paired_auroc(r_zs_q, r_s2_ts),
            "s2_hybrid_vs_s2_std_reasoning": _paired_auroc(r_s2_std, r_s2_hyb),
            "s2_hybrid_vs_s2_tool_suppress": _paired_auroc(r_s2_ts, r_s2_hyb),
            "s2_hybrid_vs_s2_prefill": _paired_auroc(r_s2_pre, r_s2_hyb),
            "s2_hybrid_vs_base_quoted": _paired_auroc(r_zs_q, r_s2_hyb),
            "brier_s2_tool_suppress_vs_s2_std": _paired_brier(r_s2_std, r_s2_ts),
            "brier_s2_hybrid_vs_s2_std": _paired_brier(r_s2_std, r_s2_hyb),
            "brier_s2_hybrid_vs_s2_prefill": _paired_brier(r_s2_pre, r_s2_hyb),
        }
        if has_s1_ts:
            r_s1_std = rows_from_reasoning_items(
                _load_items(root / "stage1_sft_opd/reasoning_frozen" / f"{task}.json")
            )
            r_s1_ts = rows_from_reasoning_items(
                _load_items(ab / "tool_suppress_stage1" / f"{task}.json")
            )
            entry["s1_tool_suppress_vs_s1_std_reasoning"] = _paired_auroc(r_s1_std, r_s1_ts)
            entry["s2_tool_suppress_vs_s1_tool_suppress"] = _paired_auroc(r_s1_ts, r_s2_ts)
        if has_zs_ts:
            r_zs_std = rows_from_reasoning_items(
                _load_items(root / "zero_shot/reasoning_frozen" / f"{task}.json")
            )
            r_zs_ts = rows_from_reasoning_items(
                _load_items(ab / "tool_suppress_zero_shot" / f"{task}.json")
            )
            entry["zs_tool_suppress_vs_zs_std_reasoning"] = _paired_auroc(r_zs_std, r_zs_ts)
            entry["s2_tool_suppress_vs_zs_tool_suppress"] = _paired_auroc(r_zs_ts, r_s2_ts)

        out["frozen"][task] = entry
        print(f"\n=== {task} ===")
        for k, v in entry.items():
            if k.startswith("brier_"):
                print(
                    f"  {k:40s} {v['a_brier']:.4f} -> {v['b_brier']:.4f}  "
                    f"delta {v['delta_brier']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
                )
            else:
                d = v["delta"]
                print(
                    f"  {k:40s} {v['a']['auroc']:.3f} -> {v['b']['auroc']:.3f}  "
                    f"delta {d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                )

    out_path = ab / "paired_diffs.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
