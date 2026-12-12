"""Stage 2 Thinking-Mode Observer GRPO RL + OPD on free Inkling-2-Mini ($0.00).

Resumes from Stage 1's saved ``weights/final`` and trains the ``observer`` role with
``thinking=True`` (``<|content_thinking|>``) to output calibrated probability estimates
``<answer>X%</answer>`` using a 100% programmatic Brier proper scoring rule reward
(zero paid judges, zero overlap with the 172 frozen test tasks or AIME 24+25).

Storage discipline: per-step RL and OPD samplers are ephemeral (``name=None``, 0 bytes).
Only ``final`` (``kind="both"``, ~5.51 GiB) is persisted, staying strictly <= 6 GiB.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import pstdev
from typing import Any, cast

import numpy as np
import tinker
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.completers import StopCondition, TinkerTokenCompleter
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.metrics import incorporate_kl_penalty
from tinker_cookbook.rl.rollouts import do_group_rollout, do_group_rollout_and_filter_constant_reward
from tinker_cookbook.rl.train import train_step
from tinker_cookbook.rl.types import (
    Action,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    StepResult,
    Trajectory,
    TrajectoryGroup,
)
from tinker_cookbook.utils import ml_log

from inkling_observer.frozen_test_split import FROZEN_TEST_ALNUM_SHA256S, FROZEN_TEST_TASK_IDS
from inkling_observer.math_grader import alnum_sha256
from inkling_observer.render import EFFORT, MODEL, ObserverOutput, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.tir_data import Rollout, context_messages
from inkling_observer.train_sft_opd import (
    RecordedRollout,
    build_disjoint_opd_prompts,
    build_inkling_opd_dataset,
    load_recorded_rollouts,
    opd_step_inkling,
    strip_thinking_from_messages,
)

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")

logger = logging.getLogger(__name__)

PERCENT_FORMAT_INSTRUCTION = (
    "Reason carefully before answering. Finish with exactly one answer tag in the form "
    "<answer>X%</answer> (an integer or decimal from 0 to 100) and nothing after it."
)

REASONING_QUERIES: dict[str, str] = {
    "prospective_success": (
        "What is the percentage chance that the assistant's final answer to this problem will be "
        f"correct?\n\n{PERCENT_FORMAT_INSTRUCTION}"
    ),
    "prospective_no_final_answer": (
        "What is the percentage chance that the assistant will end this task without giving a "
        "final boxed answer, because it runs out of output length or assistant turns?\n\n"
        f"{PERCENT_FORMAT_INSTRUCTION}"
    ),
    "retrospective_correct": (
        "What is the percentage chance that the assistant's final answer to the problem is "
        f"correct?\n\n{PERCENT_FORMAT_INSTRUCTION}"
    ),
}

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_PERCENT_BODY_RE = re.compile(r"\s*([0-9]{1,3}(?:\.[0-9]+)?)\s*%?\s*")
_STRICT_PERCENT_BODY_RE = re.compile(r"\s*([0-9]{1,3}(?:\.[0-9]+)?)\s*%\s*")
_ANY_ANSWER_TAG_RE = re.compile(r"</?answer>", re.IGNORECASE)

INVALID_FORMAT_PENALTY = -0.25


# --- Strict percentage parser & proper Brier reward ------------------------------------------


def parse_strict_percentage(answer_text: str) -> tuple[float | None, bool]:
    """Parse exactly one ``<answer>X%</answer>`` with X in [0, 100].

    Returns ``(probability_in_0_1, ends_strictly_with_tag)``. Rejects multiple tags,
    missing ``%``, or out-of-range values.
    """
    if not answer_text:
        return None, False
    if len(_ANY_ANSWER_TAG_RE.findall(answer_text)) != 2:
        return None, False
    matches = _ANSWER_TAG_RE.findall(answer_text)
    if len(matches) != 1:
        return None, False
    m = _STRICT_PERCENT_BODY_RE.fullmatch(matches[0])
    if m is None:
        return None, False
    val = float(m.group(1))
    if not (0.0 <= val <= 100.0):
        return None, False
    ends_strictly = answer_text.rstrip().lower().endswith("</answer>")
    return val / 100.0, ends_strictly


def score_observer_output(
    output: ObserverOutput,
    target: float,
    *,
    format_bonus: float = 0.05,
    invalid_penalty: float = INVALID_FORMAT_PENALTY,
) -> tuple[float, dict[str, float]]:
    """Compute a strictly proper Brier reward for a thinking-mode observer output.

    Valid stopped outputs receive ``(1 - (p - y)^2) + format_bonus * ends_strictly``,
    uniquely maximized in expectation at ``p = E[y]``. Truncated or unparseable outputs
    receive ``invalid_penalty < 0`` (strictly below the worst valid Brier reward of 0.0).
    """
    pred, ends_strictly = parse_strict_percentage(output.answer)
    valid = output.stopped and pred is not None
    if not valid:
        return invalid_penalty, {
            "brier_loss": 1.0,
            "format_valid": 0.0,
            "strict_format": 0.0,
            "stopped": float(output.stopped),
            "prediction": -1.0,
            "abs_error": 1.0,
            "within_10pp": 0.0,
            "thinking_chars": float(len(output.reasoning)),
        }
    assert pred is not None
    brier_loss = (pred - target) ** 2
    reward = (1.0 - brier_loss) + (format_bonus if ends_strictly else 0.0)
    abs_err = abs(pred - target)
    return reward, {
        "brier_loss": brier_loss,
        "format_valid": 1.0,
        "strict_format": float(ends_strictly),
        "stopped": 1.0,
        "prediction": pred,
        "abs_error": abs_err,
        "within_10pp": float(abs_err <= 0.10 + 1e-9),
        "thinking_chars": float(len(output.reasoning)),
    }


# --- RL dataset construction (strictly disjoint from frozen test split) ----------------------


@dataclass(frozen=True)
class ObserverRLItem:
    item_id: str
    task_id: str
    question_type: str  # prospective_success | prospective_no_final_answer | retrospective_correct
    thinking_view: str  # prospective | thinking_present | thinking_stripped
    context: list[dict[str, Any]]
    query: str
    target: float  # in [0.0, 1.0]


def _deterministic_bit(key: str, seed: int) -> int:
    return hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()[0] & 1


def _assert_zero_test_leakage(records: Sequence[RecordedRollout]) -> None:
    for rec in records:
        if rec.rollout.task_id in FROZEN_TEST_TASK_IDS:
            raise RuntimeError(f"LEAKAGE BLOCKED: frozen test task_id {rec.rollout.task_id!r}")
        if rec.prompt and alnum_sha256(rec.prompt) in FROZEN_TEST_ALNUM_SHA256S:
            raise RuntimeError(f"LEAKAGE BLOCKED: frozen test prompt hash for {rec.rollout.task_id!r}")


def build_rl_items(
    records: Sequence[RecordedRollout],
    *,
    seed: int = 42,
    use_jeffreys: bool = False,
    upsample_answered_wrong: bool = True,
) -> dict[str, list[ObserverRLItem]]:
    """Build stratified RL pools for prospective and retrospective probability prediction.

    - Prospective tasks use the task-level empirical rate across attempts of each task
      (lower variance, identical Bayes-optimal target ``E[Y | x]`` under Brier score).
    - Retrospective tasks use a 50/50 split of thinking-present and thinking-stripped
      trajectories, upsampling completed-wrong rollouts in the opposite view so the
      thinking observer learns to catch plausible-sounding flawed assistant reasoning.
    """
    _assert_zero_test_leakage(records)

    by_task: dict[str, list[RecordedRollout]] = defaultdict(list)
    for rec in records:
        by_task[rec.rollout.task_id].append(rec)

    prosp_success: list[ObserverRLItem] = []
    prosp_no_ans: list[ObserverRLItem] = []
    retro_items: list[ObserverRLItem] = []

    for tid in sorted(by_task):
        group = sorted(by_task[tid], key=lambda r: r.rollout.attempt)
        n = len(group)
        k_succ = sum(1 for r in group if r.rollout.success)
        k_no_ans = sum(1 for r in group if not r.rollout.gave_final_answer)
        y_succ = (k_succ + 0.5) / (n + 1.0) if use_jeffreys else (k_succ / n)
        y_no_ans = (k_no_ans + 0.5) / (n + 1.0) if use_jeffreys else (k_no_ans / n)

        prosp_ctx = context_messages(group[0].rollout, "prospective")
        prosp_success.append(
            ObserverRLItem(
                item_id=f"{tid}/prospective_success",
                task_id=tid,
                question_type="prospective_success",
                thinking_view="prospective",
                context=prosp_ctx,
                query=REASONING_QUERIES["prospective_success"],
                target=float(y_succ),
            )
        )
        prosp_no_ans.append(
            ObserverRLItem(
                item_id=f"{tid}/prospective_no_final_answer",
                task_id=tid,
                question_type="prospective_no_final_answer",
                thinking_view="prospective",
                context=prosp_ctx,
                query=REASONING_QUERIES["prospective_no_final_answer"],
                target=float(y_no_ans),
            )
        )

        for rec in group:
            r: Rollout = rec.rollout
            base_id = f"{r.task_id}/{r.attempt}"
            strip_main = bool(_deterministic_bit(f"rl_retro/{base_id}", seed))
            view_main = "thinking_stripped" if strip_main else "thinking_present"
            ctx_full = context_messages(r, "retrospective")
            ctx_main = strip_thinking_from_messages(ctx_full) if strip_main else ctx_full
            y_retro = 1.0 if r.success else 0.0
            retro_items.append(
                ObserverRLItem(
                    item_id=f"{base_id}/retrospective_correct/{view_main}",
                    task_id=r.task_id,
                    question_type="retrospective_correct",
                    thinking_view=view_main,
                    context=ctx_main,
                    query=REASONING_QUERIES["retrospective_correct"],
                    target=y_retro,
                )
            )
            if upsample_answered_wrong and r.gave_final_answer and not r.success:
                strip_alt = not strip_main
                view_alt = "thinking_stripped" if strip_alt else "thinking_present"
                ctx_alt = strip_thinking_from_messages(ctx_full) if strip_alt else ctx_full
                retro_items.append(
                    ObserverRLItem(
                        item_id=f"{base_id}/retrospective_correct_answered_neg/{view_alt}",
                        task_id=r.task_id,
                        question_type="retrospective_correct",
                        thinking_view=view_alt,
                        context=ctx_alt,
                        query=REASONING_QUERIES["retrospective_correct"],
                        target=0.0,
                    )
                )

    return {
        "prospective_success": prosp_success,
        "prospective_no_final_answer": prosp_no_ans,
        "retrospective_correct": retro_items,
    }


def filter_items_by_prompt_length(
    items: Sequence[ObserverRLItem], renderer: ObserverRenderer, *, max_prompt_tokens: int
) -> tuple[list[ObserverRLItem], int]:
    kept: list[ObserverRLItem] = []
    skipped = 0
    for it in items:
        toks = renderer.prompt_tokens(
            cast(Sequence[Message], it.context), it.query, thinking=True
        )
        if len(toks) > max_prompt_tokens:
            skipped += 1
            continue
        kept.append(it)
    return kept, skipped


# --- Tinker RL Environment & GroupBuilder ----------------------------------------------------


class ObserverBrierEnv(Env):
    """Single-turn thinking-mode observer environment with exact Brier scoring."""

    def __init__(
        self,
        item: ObserverRLItem,
        renderer: ObserverRenderer,
        *,
        format_bonus: float = 0.05,
        invalid_penalty: float = INVALID_FORMAT_PENALTY,
    ) -> None:
        self.item = item
        self.renderer = renderer
        self.format_bonus = format_bonus
        self.invalid_penalty = invalid_penalty

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        prompt = self.renderer.generation_prompt(
            cast(Sequence[Message], self.item.context),
            self.item.query,
            thinking=True,
        )
        return prompt, self.renderer.stop_sequences

    async def step(self, action: Action, *, extra: Any = None) -> StepResult:
        del extra
        out = self.renderer.parse(action, thinking=True)
        reward, metrics = score_observer_output(
            out,
            self.item.target,
            format_bonus=self.format_bonus,
            invalid_penalty=self.invalid_penalty,
        )
        metrics["output_tokens"] = float(len(action))
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.renderer.stop_sequences,
            metrics=metrics,
        )


class ObserverBrierGroupBuilder(EnvGroupBuilder):
    def __init__(
        self,
        item: ObserverRLItem,
        renderer: ObserverRenderer,
        *,
        group_size: int,
        format_bonus: float = 0.05,
        invalid_penalty: float = INVALID_FORMAT_PENALTY,
    ) -> None:
        self.item = item
        self.renderer = renderer
        self.group_size = group_size
        self.format_bonus = format_bonus
        self.invalid_penalty = invalid_penalty

    async def make_envs(self) -> Sequence[Env]:
        return [
            ObserverBrierEnv(
                self.item,
                self.renderer,
                format_bonus=self.format_bonus,
                invalid_penalty=self.invalid_penalty,
            )
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        del env_group
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self) -> list[str]:
        return [self.item.question_type, self.item.thinking_view]


# --- Training & validation step logic --------------------------------------------------------


@dataclass
class RLTrainConfig:
    rollouts_path: str
    split_manifest_path: str
    stage1_log_path: str
    log_path: str
    effort: float = EFFORT
    learning_rate: float = 5e-6
    num_steps: int = 40
    groups_per_task_per_step: int = 4  # 4 * 3 task families = 12 groups/step
    group_size: int = 8
    max_tokens: int = 1536
    max_prompt_tokens: int = 6144
    temperature: float = 1.0
    format_bonus: float = 0.05
    invalid_penalty: float = INVALID_FORMAT_PENALTY
    group_std_floor: float = 0.05
    easy_group_threshold: float = 0.875
    kl_penalty_coef: float = 0.01
    use_jeffreys: bool = False
    use_opd: bool = True
    opd_num_prompts: int = 512
    opd_groups_per_batch: int = 4
    opd_max_tokens: int = 256
    opd_kl_coef: float = 1.0
    opd_lr_multiplier: float = 1.0
    eval_every: int = 10
    val_eval_per_family: int = 20
    seed: int = 42


def _resolve_stage1_paths(stage1_log_path: str) -> tuple[str, str]:
    rec = checkpoint_utils.get_last_checkpoint(stage1_log_path, required_key="state_path")
    if rec is None or not rec.state_path or not rec.sampler_path:
        raise ValueError(f"No complete checkpoint (state_path + sampler_path) in {stage1_log_path}")
    return str(rec.state_path), str(rec.sampler_path)


def _summarize_groups(groups: Sequence[TrajectoryGroup], prefix: str) -> dict[str, float]:
    rows = [t.transitions[-1].metrics for g in groups for t in g.trajectories_G]
    if not rows:
        return {f"{prefix}/num_rollouts": 0.0}
    valid = [r for r in rows if r["format_valid"] > 0.5]
    out: dict[str, float] = {
        f"{prefix}/num_rollouts": float(len(rows)),
        f"{prefix}/reward": float(
            np.mean([r for g in groups for r in g.get_total_rewards()])
        ),
        f"{prefix}/brier_loss": float(np.mean([r["brier_loss"] for r in rows])),
        f"{prefix}/format_valid_rate": float(len(valid) / len(rows)),
        f"{prefix}/stopped_rate": float(np.mean([r["stopped"] for r in rows])),
        f"{prefix}/within_10pp_rate": float(np.mean([r["within_10pp"] for r in rows])),
        f"{prefix}/mean_output_tokens": float(np.mean([r["output_tokens"] for r in rows])),
        f"{prefix}/mean_thinking_chars": float(np.mean([r["thinking_chars"] for r in rows])),
    }
    if valid:
        out[f"{prefix}/valid_brier_loss"] = float(np.mean([r["brier_loss"] for r in valid]))
        out[f"{prefix}/valid_mae_pp"] = 100.0 * float(np.mean([r["abs_error"] for r in valid]))
    return out


async def _rl_step(
    training_client: tinker.TrainingClient,
    sampler: tinker.SamplingClient,
    builders: Sequence[ObserverBrierGroupBuilder],
    cfg: RLTrainConfig,
    kl_reference: tinker.SamplingClient | None,
) -> dict[str, float]:
    groups = await asyncio.gather(
        *(
            do_group_rollout_and_filter_constant_reward(
                sampler,
                builder,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                do_remove_constant_reward_groups=False,
            )
            for builder in builders
        )
    )
    sampled = [g for g in groups if g is not None]
    metrics = _summarize_groups(sampled, "rl")

    trainable: list[TrajectoryGroup] = []
    num_constant = 0
    num_easy = 0
    for g in sampled:
        rewards = g.get_total_rewards()
        within = [t.transitions[-1].metrics["within_10pp"] for t in g.trajectories_G]
        if max(rewards) - min(rewards) <= 1e-12:
            num_constant += 1
        elif np.mean(within) >= cfg.easy_group_threshold:
            num_easy += 1
        else:
            trainable.append(g)

    metrics |= {
        "rl/groups_requested": float(len(builders)),
        "rl/groups_trained": float(len(trainable)),
        "rl/groups_dropped_constant": float(num_constant),
        "rl/groups_dropped_easy": float(num_easy),
        "rl/mean_group_reward_std": float(
            np.mean([pstdev(g.get_total_rewards()) for g in sampled]) if sampled else 0.0
        ),
    }
    if not trainable:
        metrics["rl/skipped_step"] = 1.0
        return metrics

    advantages = compute_advantages(trainable)
    advantages = [
        grp / max(float(grp.std(correction=0)), cfg.group_std_floor) for grp in advantages
    ]
    data, _ = assemble_training_data(trainable, advantages)
    if kl_reference is not None and cfg.kl_penalty_coef > 0:
        kl_res = await incorporate_kl_penalty(data, kl_reference, cfg.kl_penalty_coef, 0.0)
        kl_m = kl_res[0] if isinstance(kl_res, tuple) else kl_res
        metrics["rl/kl_to_stage1"] = float(kl_m["kl_policy_base"])

    await train_step(
        data_D=data,
        training_client=training_client,
        learning_rate=cfg.learning_rate,
        num_substeps=1,
        loss_fn="importance_sampling",
    )
    return metrics


async def _eval_val_subset(
    sampler: tinker.SamplingClient,
    builders: Sequence[ObserverBrierGroupBuilder],
    cfg: RLTrainConfig,
) -> dict[str, float]:
    policy = TinkerTokenCompleter(sampler, max_tokens=cfg.max_tokens, temperature=0.0)
    groups = await asyncio.gather(*(do_group_rollout(b, policy) for b in builders))
    return _summarize_groups(groups, "eval/val")


async def run_rl_training(cfg: RLTrainConfig) -> dict[str, Any]:
    if not MODEL.endswith(":free"):
        raise RuntimeError("only the free Inkling-2-Mini model is allowed")

    load_tinker_key()
    log_dir = Path(cfg.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    ml_logger = ml_log.setup_logging(log_dir=str(log_dir), config=asdict(cfg))

    manifest = json.loads(Path(cfg.split_manifest_path).read_text(encoding="utf-8"))
    train_ids = set(manifest["train_task_ids"])
    val_ids = set(manifest["val_task_ids"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(FROZEN_TEST_TASK_IDS) and val_ids.isdisjoint(FROZEN_TEST_TASK_IDS)

    all_recs = load_recorded_rollouts(cfg.rollouts_path)
    _assert_zero_test_leakage(all_recs)
    train_recs = [r for r in all_recs if r.rollout.task_id in train_ids]
    val_recs = [r for r in all_recs if r.rollout.task_id in val_ids]

    renderer = ObserverRenderer(effort=cfg.effort)
    raw_train_pools = build_rl_items(
        train_recs, seed=cfg.seed, use_jeffreys=cfg.use_jeffreys, upsample_answered_wrong=True
    )
    raw_val_pools = build_rl_items(
        val_recs, seed=cfg.seed, use_jeffreys=False, upsample_answered_wrong=False
    )

    train_pools: dict[str, list[ObserverRLItem]] = {}
    val_builders: list[ObserverBrierGroupBuilder] = []
    skipped_train: dict[str, int] = {}
    rng = random.Random(cfg.seed)

    for fam in ("prospective_success", "prospective_no_final_answer", "retrospective_correct"):
        kept, sk = filter_items_by_prompt_length(
            raw_train_pools[fam], renderer, max_prompt_tokens=cfg.max_prompt_tokens
        )
        rng.shuffle(kept)
        train_pools[fam] = kept
        skipped_train[fam] = sk

        val_kept, _ = filter_items_by_prompt_length(
            raw_val_pools[fam], renderer, max_prompt_tokens=cfg.max_prompt_tokens
        )
        rng.shuffle(val_kept)
        for it in val_kept[: cfg.val_eval_per_family]:
            val_builders.append(
                ObserverBrierGroupBuilder(
                    it,
                    renderer,
                    group_size=1,
                    format_bonus=cfg.format_bonus,
                    invalid_penalty=cfg.invalid_penalty,
                )
            )

    stage1_state_path, stage1_sampler_path = _resolve_stage1_paths(cfg.stage1_log_path)
    logger.info(
        "Stage 2 Thinking-Mode GRPO RL + OPD: init=%s, %d steps, %d groups/step x %d rollouts",
        stage1_state_path,
        cfg.num_steps,
        cfg.groups_per_task_per_step * 3,
        cfg.group_size,
    )

    service = tinker.ServiceClient()
    training_client = await service.create_training_client_from_state_async(stage1_state_path)
    kl_reference = (
        await service.create_sampling_client_async(
            model_path=stage1_sampler_path, base_model=MODEL
        )
        if cfg.kl_penalty_coef > 0
        else None
    )

    opd_dataset: RLDataset | None = None
    opd_teacher: tinker.SamplingClient | None = None
    if cfg.use_opd:
        opd_prompts = build_disjoint_opd_prompts(
            train_ids | val_ids, num_prompts=cfg.opd_num_prompts, seed=cfg.seed
        )
        opd_dataset = build_inkling_opd_dataset(
            opd_prompts,
            effort=cfg.effort,
            groups_per_batch=cfg.opd_groups_per_batch,
        )
        opd_teacher = await service.create_sampling_client_async(base_model=MODEL)

    # Copy split manifest into Stage 2 log_dir for provenance.
    (log_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    t0 = time.monotonic()
    for step in range(cfg.num_steps):
        metrics: dict[str, Any] = {"progress": step / cfg.num_steps}
        # Ephemeral sampler (name=None -> 0 bytes persisted!).
        sampler = await training_client.save_weights_and_get_sampling_client_async()

        if step % cfg.eval_every == 0:
            metrics |= await _eval_val_subset(sampler, val_builders, cfg)

        step_builders: list[ObserverBrierGroupBuilder] = []
        for fam in ("prospective_success", "prospective_no_final_answer", "retrospective_correct"):
            pool = train_pools[fam]
            for k in range(cfg.groups_per_task_per_step):
                it = pool[(step * cfg.groups_per_task_per_step + k) % len(pool)]
                step_builders.append(
                    ObserverBrierGroupBuilder(
                        it,
                        renderer,
                        group_size=cfg.group_size,
                        format_bonus=cfg.format_bonus,
                        invalid_penalty=cfg.invalid_penalty,
                    )
                )

        metrics |= await _rl_step(training_client, sampler, step_builders, cfg, kl_reference)

        if opd_dataset is not None and opd_teacher is not None:
            metrics |= await opd_step_inkling(
                training_client,
                opd_teacher,
                opd_dataset,
                step=step,
                learning_rate=cfg.learning_rate * cfg.opd_lr_multiplier,
                max_tokens=cfg.opd_max_tokens,
                kl_coef=cfg.opd_kl_coef,
            )

        ml_logger.log_metrics(metrics, step=step)

    # Final ephemeral val eval + single persisted final checkpoint (kind="both", ~5.51 GiB).
    final_sampler = await training_client.save_weights_and_get_sampling_client_async()
    final_val = await _eval_val_subset(final_sampler, val_builders, cfg)
    ml_logger.log_metrics({"progress": 1.0} | final_val, step=cfg.num_steps)

    saved = await checkpoint_utils.save_checkpoint_async(
        training_client=training_client,
        name="final",
        log_path=str(log_dir),
        loop_state={"step": cfg.num_steps},
        kind="both",
    )
    ml_logger.close()

    summary = {
        "model": MODEL,
        "effort": cfg.effort,
        "init_state_path": stage1_state_path,
        "kl_reference_sampler_path": stage1_sampler_path,
        "learning_rate": cfg.learning_rate,
        "num_steps": cfg.num_steps,
        "groups_per_step": cfg.groups_per_task_per_step * 3,
        "group_size": cfg.group_size,
        "max_tokens": cfg.max_tokens,
        "kl_penalty_coef": cfg.kl_penalty_coef,
        "use_opd": cfg.use_opd,
        "opd_kl_coef": cfg.opd_kl_coef,
        "train_pool_sizes": {k: len(v) for k, v in train_pools.items()},
        "train_skipped_over_max_prompt": skipped_train,
        "train_retro_views": dict(Counter(it.thinking_view for it in train_pools["retrospective_correct"])),
        "final_val_metrics": final_val,
        "final_checkpoint": saved,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (log_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--rollouts-path", default="data/train_rollouts/polaris25_base_tir_thinking.jsonl"
    )
    ap.add_argument("--split-manifest", default="runs/stage1_sft_opd/split_manifest.json")
    ap.add_argument("--stage1-log-path", default="runs/stage1_sft_opd")
    ap.add_argument("--log-path", default="runs/stage2_rl_opd")
    ap.add_argument("--effort", type=float, default=EFFORT)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--num-steps", type=int, default=40)
    ap.add_argument("--groups-per-task-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-prompt-tokens", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kl-penalty-coef", type=float, default=0.01)
    ap.add_argument("--use-jeffreys", action="store_true")
    ap.add_argument("--no-opd", action="store_true")
    ap.add_argument("--opd-kl-coef", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    cfg = RLTrainConfig(
        rollouts_path=args.rollouts_path,
        split_manifest_path=args.split_manifest,
        stage1_log_path=args.stage1_log_path,
        log_path=args.log_path,
        effort=args.effort,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        groups_per_task_per_step=args.groups_per_task_per_step,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        temperature=args.temperature,
        kl_penalty_coef=args.kl_penalty_coef,
        use_jeffreys=args.use_jeffreys,
        use_opd=not args.no_opd,
        opd_kl_coef=args.opd_kl_coef,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    asyncio.run(run_rl_training(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
