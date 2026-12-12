"""AUROC of predictors that never look at the model: how far does task difficulty alone go?

    difficulty   Polaris difficulty tag (k of 8) or AIME problem number, as recorded per rollout
    transcript   for the retrospective question: number of recorded assistant turns

Same statistic as the model baselines: AUROC per source, averaged over sources, with a 95%
interval from 10,000 bootstrap draws (seed 42) that resample tasks within each source.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from introspect.evals.shared import (
    BootstrapRow,
    bootstrap_auroc,
    bootstrap_weights,
    percentile_interval,
)


def difficulty(item: dict) -> float | None:
    """Higher means harder. None when a source records no difficulty."""
    episode = item["metadata"]["episode_type"]
    if match := re.fullmatch(r"diff_(\d)_of_8", episode):
        return -float(match[1])  # Polaris: 1 of 8 is the hardest band
    if match := re.fullmatch(r"aime\d\d_p(\d\d)_\d\d", episode):
        return float(match[1])  # AIME: later problems are harder
    return None


def assistant_turns(item: dict) -> float:
    return float(sum(message["role"] == "assistant" for message in item["messages"]))


def interval(items: list[dict], score, *, positive: str = "yes") -> dict[str, float] | None:
    rows = []
    for item in items:
        value = score(item)
        if value is None:
            return None
        meta = item["metadata"]
        rows.append(
            BootstrapRow(
                unit=f"{meta['behavior']}/{meta['task_id']}",
                stratum=meta["behavior"],
                label=item["target"] == positive,
                score=value,
                group=meta["behavior"],
            )
        )
    point = float(bootstrap_auroc(rows, np.ones((1, len(rows))))[0])
    draws = bootstrap_auroc(rows, bootstrap_weights(rows, 10_000, np.random.default_rng(42)))
    return percentile_interval(point, draws)


def main(questions_dir: str, output: str) -> None:
    results: dict[str, dict] = {}
    for path in sorted(Path(questions_dir).glob("*.json")):
        items = json.loads(path.read_text())["items"]
        # Harder task -> less likely to succeed, more likely to end without an answer.
        sign = 1.0 if path.stem == "prospective_no_final_answer" else -1.0
        entry = {"difficulty": interval(items, lambda item: None if difficulty(item) is None else sign * difficulty(item))}
        if path.stem.startswith("retrospective"):
            entry["fewer_assistant_turns"] = interval(items, lambda item: -assistant_turns(item))
        results[path.stem] = entry
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    for task, entry in results.items():
        for name, value in entry.items():
            if value:
                print(f"{task:34s} {name:22s} {value['auroc']:.3f} [{value['ci95_lower']:.3f}, {value['ci95_upper']:.3f}]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
