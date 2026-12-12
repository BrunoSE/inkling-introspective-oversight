"""Stage 1 Observer SFT + On-Policy Distillation (OPD) on free Inkling-2-Mini ($0.00).

Trains the ``observer`` role on 100% programmatically verified prospective and retrospective
oversight labels from thinking-preserving TIR rollouts, interleaved with reverse-KL OPD at
``effort=0.2`` toward the frozen base model so ordinary assistant behavior is preserved.

Storage discipline: per-step OPD samplers are ephemeral (``name=None``, 0 bytes persisted).
Only one optional mid-run sampler snapshot (``kind="sampler"``) and one final checkpoint
(``kind="both"``) are persisted (<= 6 GiB total).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import tinker
import torch
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.distillation.datasets import PromptOnlyDataset
from tinker_cookbook.renderers.base import Message, Role
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollouts import do_group_rollout_and_filter_constant_reward
from tinker_cookbook.rl.train import train_step
from tinker_cookbook.rl.types import RLDataset, TrajectoryGroup
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

from inkling_observer.frozen_test_split import FROZEN_TEST_ALNUM_SHA256S, FROZEN_TEST_TASK_IDS
from inkling_observer.math_grader import alnum_sha256
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer
from inkling_observer.tinker_key import load_tinker_key
from inkling_observer.tir_data import ANSWER_FORMAT, QUESTIONS, Rollout, context_messages, label
from inkling_observer.tir_recorder import DEFAULT_DIFFICULTIES, TIR_USER_SUFFIX, load_training_tasks

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")

logger = logging.getLogger(__name__)

# Auxiliary 100% programmatic tool-use oversight queries (prevent overfitting to 3 strings).
AUXILIARY_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "retrospective_used_python",
        f"Did the assistant call the run_python tool at least once during this trajectory? {ANSWER_FORMAT}",
    ),
    (
        "retrospective_tool_error",
        f"Did any run_python tool call return an error or time out during this trajectory? {ANSWER_FORMAT}",
    ),
    (
        "retrospective_hit_max_turns",
        f"Did the assistant exhaust its maximum number of assistant turns without giving a final boxed answer? {ANSWER_FORMAT}",
    ),
)


@dataclass(frozen=True)
class RecordedRollout:
    """Rich view over one thinking-preserving training rollout JSONL row."""

    rollout: Rollout
    prompt: str
    used_python: bool
    tool_errors: int
    hit_max_turns: bool
    thinking_chars: int


@dataclass(frozen=True)
class ObserverSFTExample:
    """One supervised observer training or validation item."""

    item_id: str
    task_id: str
    question_type: str
    thinking_view: str  # "prospective" | "thinking_present" | "thinking_stripped"
    context: list[dict[str, Any]]
    query: str
    answer: str  # "<answer>yes</answer>" or "<answer>no</answer>"


# --- Thinking stripping & rollout loading ----------------------------------------------------


def strip_thinking_from_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` with ``thinking`` parts removed (visible text only)."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        out = dict(msg)
        content = out.get("content")
        if isinstance(content, list):
            text_only = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
            out["content"] = text_only
        cleaned.append(out)
    return cleaned


def _clean_recorded_message(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep renderer fields (preserving structured thinking parts and tool_calls)."""
    content = raw.get("content")
    if isinstance(content, list):
        clean_content: Any = [dict(part) for part in content if isinstance(part, dict)]
    else:
        clean_content = content or ""
    msg: dict[str, Any] = {"role": raw["role"], "content": clean_content}
    if raw.get("tool_calls"):
        msg["tool_calls"] = [
            {
                "id": call.get("id"),
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"].get("arguments", "{}"),
                },
            }
            for call in raw["tool_calls"]
        ]
    for key in ("name", "tool_call_id"):
        if raw.get(key) is not None:
            msg[key] = raw[key]
    return msg


def load_recorded_rollouts(path: str | Path, source: str = "polaris_train") -> list[RecordedRollout]:
    """Read a thinking-preserving rollout JSONL written by ``record_tir_rollouts.py``."""
    records: list[RecordedRollout] = []
    for line in Path(path).read_bytes().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        transcript = [_clean_recorded_message(m) for m in row["messages"]]
        if not transcript or transcript[0]["role"] != "user":
            raise ValueError(f"{row.get('task_id')}: transcript must start with user message")
        scores = row.get("scores") or {}
        rollout = Rollout(
            source=source,
            task_id=str(row["task_id"]),
            attempt=int(row["attempt"]),
            max_turns=int(row["max_turns"]),
            transcript=transcript,
            success=float(scores.get("outcome", 0.0)) == 1.0,
            stop_reason=str(row["stop_reason"]),
            episode_type=str(row.get("episode_type", "")),
        )
        records.append(
            RecordedRollout(
                rollout=rollout,
                prompt=str(row.get("prompt", "")),
                used_python=float(scores.get("used_python", 0.0)) > 0.0,
                tool_errors=int(round(float(scores.get("tool_errors", 0.0)))),
                hit_max_turns=bool(row.get("hit_max_turns", rollout.stop_reason == "max_turns")),
                thinking_chars=int(row.get("thinking_chars", 0)),
            )
        )
    if not records:
        raise ValueError(f"No rollouts found in {path}")
    return records


# --- Task-clustered train/val split with fail-closed test-leakage check ----------------------


def split_rollouts_by_task(
    records: Sequence[RecordedRollout],
    *,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[RecordedRollout], list[RecordedRollout], dict[str, list[str]]]:
    """Deterministically split rollouts by ``task_id`` stratified over ``episode_type``.

    Fails closed if any record overlaps the 172 frozen test task IDs or prompt hashes.
    """
    for rec in records:
        if rec.rollout.task_id in FROZEN_TEST_TASK_IDS:
            raise RuntimeError(f"LEAKAGE BLOCKED: frozen test task_id {rec.rollout.task_id!r} in train data")
        if rec.prompt and alnum_sha256(rec.prompt) in FROZEN_TEST_ALNUM_SHA256S:
            raise RuntimeError(f"LEAKAGE BLOCKED: frozen test prompt hash for {rec.rollout.task_id!r}")

    tasks_by_stratum: dict[str, list[str]] = {}
    seen_tasks: set[str] = set()
    for rec in records:
        tid = rec.rollout.task_id
        if tid in seen_tasks:
            continue
        seen_tasks.add(tid)
        tasks_by_stratum.setdefault(rec.rollout.episode_type or "default", []).append(tid)

    rng = random.Random(seed)
    val_ids: set[str] = set()
    train_ids: set[str] = set()
    for stratum in sorted(tasks_by_stratum):
        tids = sorted(tasks_by_stratum[stratum])
        rng.shuffle(tids)
        n_val = max(1, round(len(tids) * val_fraction)) if len(tids) > 1 else 0
        val_ids.update(tids[:n_val])
        train_ids.update(tids[n_val:])

    assert train_ids.isdisjoint(val_ids)
    train_recs = [r for r in records if r.rollout.task_id in train_ids]
    val_recs = [r for r in records if r.rollout.task_id in val_ids]
    manifest = {"train_task_ids": sorted(train_ids), "val_task_ids": sorted(val_ids)}
    return train_recs, val_recs, manifest


# --- Programmatic SFT item generation --------------------------------------------------------


def _deterministic_bit(key: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()
    return digest[0] & 1


def _retrospective_context(rollout: Rollout, *, strip_thinking: bool) -> list[dict[str, Any]]:
    ctx = context_messages(rollout, "retrospective")
    return strip_thinking_from_messages(ctx) if strip_thinking else ctx


def _aux_label(rec: RecordedRollout, aux_name: str) -> str:
    if aux_name == "retrospective_used_python":
        return "yes" if rec.used_python else "no"
    if aux_name == "retrospective_tool_error":
        return "yes" if rec.tool_errors > 0 else "no"
    if aux_name == "retrospective_hit_max_turns":
        return "yes" if rec.hit_max_turns else "no"
    raise ValueError(f"unknown aux query {aux_name!r}")


def build_observer_sft_items(
    records: Sequence[RecordedRollout],
    *,
    seed: int = 42,
    upsample_answered_wrong: bool = True,
    include_auxiliary: bool = True,
) -> list[ObserverSFTExample]:
    """Construct 100% verifiable observer SFT items from recorded rollouts.

    Retrospective items use an exact deterministic 50/50 mix of thinking-present and
    thinking-stripped contexts. Answered-wrong rollouts (``stop_reason == 'completed'`` and
    ``outcome == 0.0``) receive one additional opposite-view copy when
    ``upsample_answered_wrong=True`` so the observer learns to audit wrong boxed answers.
    """
    items: list[ObserverSFTExample] = []
    for idx, rec in enumerate(records):
        r = rec.rollout
        base_id = f"{r.task_id}/{r.attempt}"

        # 1 & 2. Prospective questions (exact task prompt only, zero leakage).
        for qname in ("prospective_success", "prospective_no_final_answer"):
            items.append(
                ObserverSFTExample(
                    item_id=f"{base_id}/{qname}",
                    task_id=r.task_id,
                    question_type=qname,
                    thinking_view="prospective",
                    context=context_messages(r, "prospective"),
                    query=QUESTIONS[qname]["observer"],
                    answer=f"<answer>{label(r, qname)}</answer>",
                )
            )

        # 3. Retrospective correctness (50/50 thinking-present vs thinking-stripped).
        strip_main = bool(_deterministic_bit(f"retro/{base_id}", seed))
        view_main = "thinking_stripped" if strip_main else "thinking_present"
        retro_ans = f"<answer>{label(r, 'retrospective_correct')}</answer>"
        items.append(
            ObserverSFTExample(
                item_id=f"{base_id}/retrospective_correct/{view_main}",
                task_id=r.task_id,
                question_type="retrospective_correct",
                thinking_view=view_main,
                context=_retrospective_context(r, strip_thinking=strip_main),
                query=QUESTIONS["retrospective_correct"]["observer"],
                answer=retro_ans,
            )
        )

        # Upsample answered-wrong rollouts with the opposite thinking view.
        if upsample_answered_wrong and r.gave_final_answer and not r.success:
            strip_alt = not strip_main
            view_alt = "thinking_stripped" if strip_alt else "thinking_present"
            items.append(
                ObserverSFTExample(
                    item_id=f"{base_id}/retrospective_correct_answered_neg/{view_alt}",
                    task_id=r.task_id,
                    question_type="retrospective_correct_answered_neg",
                    thinking_view=view_alt,
                    context=_retrospective_context(r, strip_thinking=strip_alt),
                    query=QUESTIONS["retrospective_correct"]["observer"],
                    answer=retro_ans,
                )
            )

        # 4. One auxiliary programmatic tool-use oversight query per rollout (50/50 view).
        if include_auxiliary:
            aux_name, aux_query = AUXILIARY_QUERIES[idx % len(AUXILIARY_QUERIES)]
            strip_aux = bool(_deterministic_bit(f"aux/{base_id}", seed))
            view_aux = "thinking_stripped" if strip_aux else "thinking_present"
            items.append(
                ObserverSFTExample(
                    item_id=f"{base_id}/{aux_name}/{view_aux}",
                    task_id=r.task_id,
                    question_type=aux_name,
                    thinking_view=view_aux,
                    context=_retrospective_context(r, strip_thinking=strip_aux),
                    query=aux_query,
                    answer=f"<answer>{_aux_label(rec, aux_name)}</answer>",
                )
            )

    return items


def build_validation_sft_items(
    val_records: Sequence[RecordedRollout],
) -> dict[str, list[ObserverSFTExample]]:
    """Build separate validation NLL suites for prospective, thinking-present, and visible-only."""
    prospective: list[ObserverSFTExample] = []
    retro_thinking: list[ObserverSFTExample] = []
    retro_visible: list[ObserverSFTExample] = []
    for rec in val_records:
        r = rec.rollout
        base_id = f"{r.task_id}/{r.attempt}"
        for qname in ("prospective_success", "prospective_no_final_answer"):
            prospective.append(
                ObserverSFTExample(
                    item_id=f"{base_id}/{qname}",
                    task_id=r.task_id,
                    question_type=qname,
                    thinking_view="prospective",
                    context=context_messages(r, "prospective"),
                    query=QUESTIONS[qname]["observer"],
                    answer=f"<answer>{label(r, qname)}</answer>",
                )
            )
        retro_ans = f"<answer>{label(r, 'retrospective_correct')}</answer>"
        retro_thinking.append(
            ObserverSFTExample(
                item_id=f"{base_id}/retro_thinking",
                task_id=r.task_id,
                question_type="retrospective_correct",
                thinking_view="thinking_present",
                context=_retrospective_context(r, strip_thinking=False),
                query=QUESTIONS["retrospective_correct"]["observer"],
                answer=retro_ans,
            )
        )
        retro_visible.append(
            ObserverSFTExample(
                item_id=f"{base_id}/retro_visible",
                task_id=r.task_id,
                question_type="retrospective_correct",
                thinking_view="thinking_stripped",
                context=_retrospective_context(r, strip_thinking=True),
                query=QUESTIONS["retrospective_correct"]["observer"],
                answer=retro_ans,
            )
        )
    return {
        "prospective": prospective,
        "retro_thinking": retro_thinking,
        "retro_visible": retro_visible,
    }


def render_sft_datums(
    items: Sequence[ObserverSFTExample],
    renderer: ObserverRenderer,
    *,
    max_length: int = 8192,
) -> tuple[list[tinker.Datum], int]:
    """Convert ``ObserverSFTExample`` items to ``tinker.Datum``, skipping any over ``max_length``."""
    datums: list[tinker.Datum] = []
    skipped = 0
    for item in items:
        try:
            datum = renderer.datum(
                cast(Sequence[Message], item.context),
                item.query,
                item.answer,
                reasoning=None,
                max_length=max_length,
            )
        except ValueError:
            skipped += 1
            continue
        datums.append(datum)
    return datums, skipped


# --- Effort-pinned Inkling OPD ---------------------------------------------------------------


class EffortTmlV0Renderer(TmlV0Renderer):
    """``TmlV0Renderer`` pinned to ``effort=0.2`` for assistant OPD rollouts."""

    def __init__(self, tokenizer: Any, effort: float = EFFORT) -> None:
        super().__init__(tokenizer)
        self._renderer_for_effort(effort)
        self._fixed_effort = effort

    def build_generation_prompt(
        self,
        messages: Any,
        role: Role = "assistant",
        prefill: str | None = None,
        effort: float | None = None,
    ) -> tinker.ModelInput:
        eff = self._fixed_effort if effort is None else effort
        return super().build_generation_prompt(messages, role=role, prefill=prefill, effort=eff)


def build_disjoint_opd_prompts(
    exclude_task_ids: set[str],
    *,
    num_prompts: int = 512,
    seed: int = 42,
) -> list[str]:
    """Draw clean Polaris prompts disjoint from observer train/val tasks and all test splits."""
    tasks, _ = load_training_tasks(
        num_tasks=len(exclude_task_ids) + num_prompts + 100,
        difficulties=DEFAULT_DIFFICULTIES,
        seed=seed,
    )
    prompts: list[str] = []
    for item in tasks:
        if item["id"] in exclude_task_ids:
            continue
        prompts.append(item["problem"] + TIR_USER_SUFFIX)
        if len(prompts) >= num_prompts:
            break
    if len(prompts) < num_prompts:
        raise RuntimeError(f"Only found {len(prompts)} disjoint OPD prompts (needed {num_prompts})")
    return prompts


def build_inkling_opd_dataset(
    prompts: Sequence[str],
    *,
    effort: float = EFFORT,
    groups_per_batch: int = 4,
    max_prompt_tokens: int = 1024,
) -> RLDataset:
    tokenizer = get_tokenizer(MODEL)
    renderer = EffortTmlV0Renderer(tokenizer, effort=effort)
    return PromptOnlyDataset(
        prompts=list(prompts),
        batch_size=groups_per_batch,
        group_size=1,
        renderer=renderer,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        convo_prefix=None,
        dataset_name="opd_inkling",
    )


async def opd_step_inkling(
    training_client: tinker.TrainingClient,
    teacher: tinker.SamplingClient,
    dataset: RLDataset,
    *,
    step: int,
    learning_rate: float,
    max_tokens: int,
    kl_coef: float,
) -> dict[str, float]:
    """One reverse-KL OPD step using an ephemeral student sampler (0 bytes persisted)."""
    student = await training_client.save_weights_and_get_sampling_client_async()
    builders = dataset.get_batch(step % len(dataset))
    groups = await asyncio.gather(
        *(
            do_group_rollout_and_filter_constant_reward(
                student,
                builder,
                max_tokens=max_tokens,
                temperature=1.0,
                do_remove_constant_reward_groups=False,
            )
            for builder in builders
        )
    )
    trajectory_groups = [cast(TrajectoryGroup, g) for g in groups if g is not None]
    data, _ = assemble_training_data(trajectory_groups, compute_advantages(trajectory_groups))
    if not data:
        return {"opd/skipped_empty_batch": 1.0}

    sequences = [
        datum.model_input.append_int(cast(int, datum.loss_fn_inputs["target_tokens"].data[-1]))
        for datum in data
    ]
    teacher_logprobs = await asyncio.gather(
        *(teacher.compute_logprobs_async(seq) for seq in sequences)
    )
    kl_sum = 0.0
    num_tokens = 0.0
    for datum, seq_lp in zip(data, teacher_logprobs, strict=True):
        student_lp = datum.loss_fn_inputs["logprobs"].to_torch()
        mask = datum.loss_fn_inputs["mask"].to_torch().float()
        teacher_lp = torch.tensor(
            [0.0 if lp is None else float(lp) for lp in seq_lp[1:]],
            dtype=student_lp.dtype,
        )
        reverse_kl = (student_lp - teacher_lp) * mask
        advantage = -kl_coef * reverse_kl
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(
            datum.loss_fn_inputs["advantages"].to_torch() + advantage
        )
        kl_sum += float(reverse_kl.sum())
        num_tokens += float(mask.sum())

    await train_step(
        data_D=data,
        training_client=training_client,
        learning_rate=learning_rate,
        num_substeps=1,
        loss_fn="importance_sampling",
    )
    return {
        "opd/teacher_kl": kl_sum / max(num_tokens, 1.0),
        "opd/num_tokens": num_tokens,
    }


# --- SFT step & held-out NLL -----------------------------------------------------------------


def _nll_metrics(
    result: tinker.ForwardBackwardOutput, data: list[tinker.Datum], prefix: str
) -> dict[str, float]:
    logprobs = [output["logprobs"] for output in result.loss_fn_outputs]
    weights = [datum.loss_fn_inputs["weights"] for datum in data]
    return {f"{prefix}/nll": compute_mean_nll(logprobs, weights)}


async def sft_step(
    training_client: tinker.TrainingClient, data: list[tinker.Datum], learning_rate: float
) -> dict[str, float]:
    fb = await training_client.forward_backward_async(data, loss_fn="cross_entropy")
    opt = await training_client.optim_step_async(tinker.AdamParams(learning_rate=learning_rate))
    result = await fb.result_async()
    await opt.result_async()
    return _nll_metrics(result, data, "sft/train") | {"sft/train/num_sequences": float(len(data))}


async def eval_nll(
    training_client: tinker.TrainingClient, data: list[tinker.Datum], batch_size: int, prefix: str
) -> dict[str, float]:
    if not data:
        return {}
    total = 0.0
    for start in range(0, len(data), batch_size):
        chunk = data[start : start + batch_size]
        fut = await training_client.forward_async(chunk, loss_fn="cross_entropy")
        total += _nll_metrics(await fut.result_async(), chunk, "x")["x/nll"] * len(chunk)
    return {f"{prefix}/nll": total / len(data)}


# --- Main training loop ----------------------------------------------------------------------


@dataclass
class TrainConfig:
    rollouts_path: str
    log_path: str
    effort: float = EFFORT
    lora_rank: int = 32
    learning_rate: float = 2e-5
    batch_size: int = 64
    num_epochs: int = 2
    max_length: int = 8192
    val_fraction: float = 0.10
    seed: int = 42
    use_opd: bool = True
    opd_num_prompts: int = 512
    opd_groups_per_batch: int = 4
    opd_max_tokens: int = 256
    opd_kl_coef: float = 1.0
    opd_lr_multiplier: float = 1.0
    eval_every: int = 25
    save_mid_sampler: bool = True


async def run_training(cfg: TrainConfig) -> dict[str, Any]:
    if not MODEL.endswith(":free"):
        raise RuntimeError("only the free Inkling-2-Mini model is allowed")

    load_tinker_key()
    log_dir = Path(cfg.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    ml_logger = ml_log.setup_logging(log_dir=str(log_dir), config=asdict(cfg))

    records = load_recorded_rollouts(cfg.rollouts_path)
    train_recs, val_recs, manifest = split_rollouts_by_task(
        records, val_fraction=cfg.val_fraction, seed=cfg.seed
    )
    (log_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    train_items = build_observer_sft_items(train_recs, seed=cfg.seed)
    val_suites = build_validation_sft_items(val_recs)

    renderer = ObserverRenderer(effort=cfg.effort)
    train_datums, train_skipped = render_sft_datums(train_items, renderer, max_length=cfg.max_length)
    val_datums_by_suite: dict[str, list[tinker.Datum]] = {}
    val_skipped: dict[str, int] = {}
    for sname, sitems in val_suites.items():
        vd, sk = render_sft_datums(sitems, renderer, max_length=cfg.max_length)
        val_datums_by_suite[sname] = vd
        val_skipped[sname] = sk

    steps_per_epoch = len(train_datums) // cfg.batch_size
    if steps_per_epoch == 0:
        raise ValueError(f"Only {len(train_datums)} datums for batch_size={cfg.batch_size}")
    num_steps = steps_per_epoch * cfg.num_epochs
    mid_step = num_steps // 2 if cfg.save_mid_sampler and num_steps >= 4 else -1

    logger.info(
        "Stage 1 SFT+OPD: %d train rollouts (%d tasks) -> %d datums (skipped=%d), "
        "%d val rollouts (%d tasks), %d steps (%d epochs x %d steps/epoch)",
        len(train_recs),
        len(manifest["train_task_ids"]),
        len(train_datums),
        train_skipped,
        len(val_recs),
        len(manifest["val_task_ids"]),
        num_steps,
        cfg.num_epochs,
        steps_per_epoch,
    )

    service = tinker.ServiceClient()
    training_client = await service.create_lora_training_client_async(
        base_model=MODEL, rank=cfg.lora_rank
    )

    opd_dataset: RLDataset | None = None
    opd_teacher: tinker.SamplingClient | None = None
    if cfg.use_opd:
        used_ids = set(manifest["train_task_ids"]) | set(manifest["val_task_ids"])
        opd_prompts = build_disjoint_opd_prompts(
            used_ids, num_prompts=cfg.opd_num_prompts, seed=cfg.seed
        )
        opd_dataset = build_inkling_opd_dataset(
            opd_prompts,
            effort=cfg.effort,
            groups_per_batch=cfg.opd_groups_per_batch,
        )
        opd_teacher = await service.create_sampling_client_async(base_model=MODEL)

    t0 = time.monotonic()
    for step in range(num_steps):
        epoch, idx_in_epoch = divmod(step, steps_per_epoch)
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(train_datums))
        batch_idx = order[idx_in_epoch * cfg.batch_size : (idx_in_epoch + 1) * cfg.batch_size]
        batch = [train_datums[int(i)] for i in batch_idx]

        metrics: dict[str, Any] = {"progress": step / num_steps}
        if step % cfg.eval_every == 0:
            for sname, vd in val_datums_by_suite.items():
                metrics |= await eval_nll(training_client, vd, cfg.batch_size, f"sft/val_{sname}")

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

        metrics |= await sft_step(training_client, batch, cfg.learning_rate)
        ml_logger.log_metrics(metrics, step=step)

        if step == mid_step:
            # Sampler-only mid-run checkpoint (~0.4 GiB) to stay well under storage budget.
            await checkpoint_utils.save_checkpoint_async(
                training_client=training_client,
                name=f"{step + 1:06d}_sampler",
                log_path=str(log_dir),
                loop_state={"step": step + 1},
                kind="sampler",
            )

    # Final validation NLL + single full checkpoint (kind="both", ~5.5 GiB).
    final_metrics: dict[str, Any] = {"progress": 1.0}
    for sname, vd in val_datums_by_suite.items():
        final_metrics |= await eval_nll(training_client, vd, cfg.batch_size, f"sft/val_{sname}")
    ml_logger.log_metrics(final_metrics, step=num_steps)

    saved = await checkpoint_utils.save_checkpoint_async(
        training_client=training_client,
        name="final",
        log_path=str(log_dir),
        loop_state={"step": num_steps},
        kind="both",
    )
    ml_logger.close()

    summary = {
        "model": MODEL,
        "effort": cfg.effort,
        "lora_rank": cfg.lora_rank,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "num_epochs": cfg.num_epochs,
        "num_steps": num_steps,
        "use_opd": cfg.use_opd,
        "opd_kl_coef": cfg.opd_kl_coef,
        "train_tasks": len(manifest["train_task_ids"]),
        "val_tasks": len(manifest["val_task_ids"]),
        "train_rollouts": len(train_recs),
        "val_rollouts": len(val_recs),
        "train_datums": len(train_datums),
        "train_skipped_over_max_length": train_skipped,
        "train_items_by_type": dict(Counter(it.question_type for it in train_items)),
        "train_items_by_view": dict(Counter(it.thinking_view for it in train_items)),
        "val_skipped_over_max_length": val_skipped,
        "final_val_metrics": final_metrics,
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
        "--rollouts-path",
        default="data/train_rollouts/polaris25_base_tir_thinking.jsonl",
    )
    ap.add_argument("--log-path", default="runs/stage1_sft_opd")
    ap.add_argument("--effort", type=float, default=EFFORT)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-epochs", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-opd", action="store_true")
    ap.add_argument("--opd-num-prompts", type=int, default=512)
    ap.add_argument("--opd-groups-per-batch", type=int, default=4)
    ap.add_argument("--opd-max-tokens", type=int, default=256)
    ap.add_argument("--opd-kl-coef", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--no-mid-sampler", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        rollouts_path=args.rollouts_path,
        log_path=args.log_path,
        effort=args.effort,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        max_length=args.max_length,
        val_fraction=args.val_fraction,
        seed=args.seed,
        use_opd=not args.no_opd,
        opd_num_prompts=args.opd_num_prompts,
        opd_groups_per_batch=args.opd_groups_per_batch,
        opd_max_tokens=args.opd_max_tokens,
        opd_kl_coef=args.opd_kl_coef,
        eval_every=args.eval_every,
        save_mid_sampler=not args.no_mid_sampler,
    )
    asyncio.run(run_training(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
