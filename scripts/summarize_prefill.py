"""Table of prefill AUROCs for several methods, with paired differences.

    uv run python scripts/summarize_prefill.py results/zero_shot observer assistant_follow_up quoted_transcript

AUROC is per source, averaged over sources. Intervals are 95% percentile intervals from 10,000
bootstrap draws (seed 42) that resample tasks within each source. A difference between two
methods uses the same draws for both, so it is paired on tasks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from introspect.evals.shared import BootstrapRow, bootstrap_auroc, bootstrap_weights

DRAWS, SEED = 10_000, 42


def rows(results: list[dict]) -> list[BootstrapRow]:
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


def fmt(point: float, draws: np.ndarray) -> str:
    low, high = np.nanquantile(draws, [0.025, 0.975])
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]"


def main(root: str, methods: list[str]) -> None:
    summary: dict[str, dict] = {}
    tasks = sorted(path.stem for path in Path(root, methods[0]).glob("*.json") if path.stem != "summary")
    for task in tasks:
        loaded = {m: json.loads(Path(root, m, f"{task}.json").read_text()) for m in methods}
        method_rows = {m: rows(data["items"]) for m, data in loaded.items()}
        reference = method_rows[methods[0]]
        for other in method_rows.values():  # same questions, same labels, same order
            assert [(r.unit, r.label) for r in other] == [(r.unit, r.label) for r in reference]
        weights = bootstrap_weights(reference, DRAWS, np.random.default_rng(SEED))
        ones = np.ones((1, len(reference)))
        point = {m: float(bootstrap_auroc(r, ones)[0]) for m, r in method_rows.items()}
        draws = {m: bootstrap_auroc(r, weights) for m, r in method_rows.items()}
        sources = sorted({r.group for r in reference})
        positives = sum(r.label for r in reference)
        print(f"\n{task}  (n={len(reference)} rollouts, {len({r.unit for r in reference})} tasks, "
              f"{positives} yes / {len(reference) - positives} no, sources: {', '.join(sources)})")
        summary[task] = {"n": len(reference), "methods": {}, "differences": {}}
        for m in methods:
            metrics = loaded[m]["metrics"]
            low, high = np.nanquantile(draws[m], [0.025, 0.975])
            per_source = {s: round(metrics[f"{s}/auroc"], 3) for s in sources}
            print(f"  {m:22s} {point[m]:.3f} [{low:.3f}, {high:.3f}]  mass {metrics['mean_answer_mass']:.3f}  "
                  f"P(yes) on yes/no items {metrics['positive_mean_score']:.2f}/{metrics['negative_mean_score']:.2f}  {per_source}")
            summary[task]["methods"][m] = {
                "auroc": point[m], "ci95": [float(low), float(high)], "per_source": per_source,
                "mean_answer_mass": metrics["mean_answer_mass"],
                "mean_p_yes_on_yes": metrics["positive_mean_score"],
                "mean_p_yes_on_no": metrics["negative_mean_score"],
            }
        for m in methods[1:]:
            diff = draws[methods[0]] - draws[m]
            print(f"  {methods[0]} - {m:20s} {fmt(point[methods[0]] - point[m], diff)}")
            low, high = np.nanquantile(diff, [0.025, 0.975])
            summary[task]["differences"][f"{methods[0]}-{m}"] = {
                "difference": point[methods[0]] - point[m], "ci95": [float(low), float(high)]}
    Path(root, "summary_table.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
