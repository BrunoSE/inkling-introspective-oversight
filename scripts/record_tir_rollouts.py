"""CLI to record thinking-preserving TIR training rollouts on free Inkling-2-Mini.

Intended to run on Colab CPU High-RAM via ``tinker-cpu-driver`` so model-written Python
executes inside the ephemeral Colab VM rather than on the local laptop.

0-CU local verification (selects tasks + asserts 0 overlap, makes zero API calls):
    uv run python scripts/record_tir_rollouts.py --dry-run-tasks --num-tasks 800

Colab launch (via tinker-cpu-driver; pass --dry-run first to inspect bundle & guardrails):
    uv run --directory <path-to-tinker-cpu-driver> tinker-colab run \\
      --source-dir . \\
      --script scripts/record_tir_rollouts.py \\
      --output-mode file \\
      --local-output data/train_rollouts/polaris25_base_tir_thinking.jsonl \\
      -- --num-tasks 800 --attempts 2 --effort 0.2 --max-tokens 3072 --max-turns 4 --max-concurrent 12
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
from pathlib import Path

from inkling_observer.render import EFFORT, MODEL
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.tir_recorder import (
    DEFAULT_DIFFICULTIES,
    load_training_tasks,
    record_rollout_dataset,
)

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out",
        default="data/train_rollouts/polaris25_base_tir_thinking.jsonl",
        help="Destination JSONL path (automatically rewritten by tinker-colab on remote runs)",
    )
    ap.add_argument("--num-tasks", type=int, default=800)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--difficulties", default=",".join(DEFAULT_DIFFICULTIES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", type=float, default=EFFORT)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-concurrent", type=int, default=12)
    ap.add_argument("--python-timeout-s", type=float, default=3.0)
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Optional tinker:// sampler URI (base model verified :free by runtime guardrail)",
    )
    ap.add_argument("--no-resume", action="store_true", help="Overwrite --out instead of resuming")
    ap.add_argument(
        "--dry-run-tasks",
        action="store_true",
        help="Select tasks, run 0-overlap verification, print stats, and exit without API calls",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    difficulties = tuple(d.strip() for d in args.difficulties.split(",") if d.strip())

    tasks, stats = load_training_tasks(
        num_tasks=args.num_tasks,
        difficulties=difficulties,
        seed=args.seed,
    )
    print(json.dumps({"selection": dataclasses.asdict(stats)}, indent=2), flush=True)
    if args.dry_run_tasks:
        return 0

    load_tinker_key()
    summary = asyncio.run(
        record_rollout_dataset(
            tasks,
            out_path=Path(args.out),
            model_path=args.checkpoint,
            effort=args.effort,
            attempts=args.attempts,
            max_tokens=args.max_tokens,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_concurrent=args.max_concurrent,
            python_timeout_s=args.python_timeout_s,
            resume=not args.no_resume,
        )
    )
    print(json.dumps({"recording": summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
