"""Paired task-clustered bootstrap diffs comparing two prefill eval directories.

    uv run python scripts/compare_checkpoints.py results/zero_shot results/stage1_sft_opd

Uses the exact same 10,000-draw task-clustered bootstrap (seed 42) as ``summarize_prefill.py``
so differences are paired on tasks within each evaluation source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from introspect.evals.shared import BootstrapRow, bootstrap_auroc, bootstrap_weights

DRAWS, SEED = 10_000, 42


def _rows(results: list[dict[str, Any]]) -> list[BootstrapRow]:
    return [
        BootstrapRow(
            unit=f"{r['metadata']['behavior']}/{r['metadata']['task_id']}",
            stratum=r["metadata"]["behavior"],
            label=r["target"] == "yes",
            score=r["normalized_scores"]["yes"],
            group=r["metadata"]["behavior"],
        )
        for r in sorted(results, key=lambda r: r["item_id"])
    ]


def _paired_diff(
    rows_a: list[BootstrapRow], rows_b: list[BootstrapRow]
) -> dict[str, Any]:
    assert [(r.unit, r.label) for r in rows_a] == [(r.unit, r.label) for r in rows_b]
    weights = bootstrap_weights(rows_a, DRAWS, np.random.default_rng(SEED))
    ones = np.ones((1, len(rows_a)))
    pt_a = float(bootstrap_auroc(rows_a, ones)[0])
    pt_b = float(bootstrap_auroc(rows_b, ones)[0])
    draws_a = bootstrap_auroc(rows_a, weights)
    draws_b = bootstrap_auroc(rows_b, weights)
    diff = draws_b - draws_a
    a_lo, a_hi = np.nanquantile(draws_a, [0.025, 0.975])
    b_lo, b_hi = np.nanquantile(draws_b, [0.025, 0.975])
    d_lo, d_hi = np.nanquantile(diff, [0.025, 0.975])
    return {
        "n": len(rows_a),
        "tasks": len({r.unit for r in rows_a}),
        "baseline": {"auroc": pt_a, "ci95": [float(a_lo), float(a_hi)]},
        "trained": {"auroc": pt_b, "ci95": [float(b_lo), float(b_hi)]},
        "delta": {"difference": pt_b - pt_a, "ci95": [float(d_lo), float(d_hi)]},
    }


def main(base_root: str, trained_root: str) -> None:
    base = Path(base_root)
    trained = Path(trained_root)
    methods = ["observer", "assistant_follow_up", "quoted_transcript"]
    tasks = sorted(
        p.stem for p in (trained / "observer").glob("*.json") if p.stem != "summary"
    )
    out: dict[str, dict[str, Any]] = {}
    for task_name in tasks:
        out[task_name] = {}
        print(f"\n=== {task_name} ===")
        for m in methods:
            if not (base / m / f"{task_name}.json").exists() or not (
                trained / m / f"{task_name}.json"
            ).exists():
                continue
            ra = _rows(json.loads((base / m / f"{task_name}.json").read_text())["items"])
            rb = _rows(json.loads((trained / m / f"{task_name}.json").read_text())["items"])
            res = _paired_diff(ra, rb)
            out[task_name][f"{m}_vs_base_{m}"] = res
            d = res["delta"]
            print(
                f"  {m:22s} {res['baseline']['auroc']:.3f} -> {res['trained']['auroc']:.3f}  "
                f"delta {d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
            )
        # Also compare trained observer directly against zero-shot quoted_transcript.
        if (base / "quoted_transcript" / f"{task_name}.json").exists():
            rq = _rows(
                json.loads((base / "quoted_transcript" / f"{task_name}.json").read_text())["items"]
            )
            ro = _rows(
                json.loads((trained / "observer" / f"{task_name}.json").read_text())["items"]
            )
            res = _paired_diff(rq, ro)
            out[task_name]["trained_observer_vs_base_quoted"] = res
            d = res["delta"]
            print(
                f"  {'obs vs base_quoted':22s} {res['baseline']['auroc']:.3f} -> {res['trained']['auroc']:.3f}  "
                f"delta {d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
            )

    out_path = trained / "paired_vs_zero_shot.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
