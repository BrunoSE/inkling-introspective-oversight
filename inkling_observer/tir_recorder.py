"""Thinking-preserving multi-turn TIR rollout recorder for free Inkling-2-Mini.

Records competition-math rollouts with the exact ``run_python`` tool loop, system prompt, and
``tml_v0`` renderer (``effort=0.2``) used in ``inkling-experiments``, while preserving every
assistant turn's ``thinking`` content parts so retrospective observer training sees the exact
context the model computed from.

Designed to run remotely on Colab CPU High-RAM via ``tinker-cpu-driver`` so model-written
Python never executes on the local laptop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import shutil
import signal
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import tinker
from tinker_cookbook.renderers.base import Message, ParseTermination, get_text_content

from inkling_observer.frozen_test_split import (
    AIME_TEST_TASK_HASHES,
    FROZEN_TEST_ALNUM_SHA256S,
    FROZEN_TEST_TASK_IDS,
    POLARIS_TEST_TASK_HASHES,
)
from inkling_observer.math_grader import (
    alnum_problem,
    alnum_sha256,
    grade_math_answer,
    jaccard_similarity,
    norm_problem,
    parse_rational,
    word_shingles,
)
from inkling_observer.render import EFFORT, MODEL, ObserverRenderer
from inkling_observer.tir_data import RUN_PYTHON_TOOL, TIR_SYSTEM_PROMPT, task_prefix

if MODEL != "thinkingmachines/Inkling-2-Mini:peft:65536:free" or not MODEL.endswith(":free"):
    raise RuntimeError("only the free Inkling-2-Mini model is allowed")

logger = logging.getLogger(__name__)

MAX_CODE_CHARS = 10_000
DEFAULT_DIFFICULTIES: tuple[str, ...] = ("2/8", "3/8", "4/8", "5/8")
NEAR_DUP_JACCARD_THRESHOLD = 0.50
NEAR_DUP_SUBSTRING_MIN_LEN = 60

TIR_USER_SUFFIX = (
    "\n\nSolve the problem and put your final simplified numerical answer "
    "(an integer or reduced fraction) inside \\boxed{}."
)


# --- Task selection with strict 0-overlap (exact + near-duplicate) ---------------------------


@dataclass(frozen=True)
class SelectionStats:
    total_candidates: int
    selected_count: int
    excluded_exact: int
    excluded_near_dup: int
    selected_by_difficulty: dict[str, int]
    max_shingle_jaccard_vs_forbidden: float
    verified_frozen_hashes: int


def _polaris_index_from_id(task_id: str) -> int | None:
    if not task_id.startswith("polaris_"):
        return None
    try:
        return int(task_id.split("_", 1)[1])
    except ValueError:
        return None


def _build_forbidden_corpus(
    polaris_rows: Sequence[dict[str, Any]],
    math500_rows: Sequence[dict[str, Any]],
    aime24_rows: Sequence[dict[str, Any]],
    aime25_rows: Sequence[dict[str, Any]],
    *,
    extra_forbidden_ids: Sequence[str] = (),
    extra_forbidden_prompts: Sequence[str] = (),
    verify_frozen_hashes: bool = True,
    exclude_heldout_pools: bool = True,
) -> tuple[set[str], set[str], set[str], set[str], list[tuple[frozenset[str], str]], int]:
    """Assemble every forbidden ID, normalized text, hash, and shingle signature."""
    forbidden_ids: set[str] = set(FROZEN_TEST_TASK_IDS) | set(extra_forbidden_ids)
    forbidden_hashes: set[str] = set(FROZEN_TEST_ALNUM_SHA256S)
    forbidden_norm: set[str] = set()
    forbidden_alnum: set[str] = set()
    shingle_targets: list[tuple[frozenset[str], str]] = []
    seen_target_alnum: set[str] = set()

    def _add_forbidden_text(prob: str, *, include_in_shingles: bool) -> None:
        if not prob:
            return
        pn = norm_problem(prob)
        pa = alnum_problem(prob)
        forbidden_norm.add(pn)
        forbidden_alnum.add(pa)
        forbidden_hashes.add(alnum_sha256(prob))
        if include_in_shingles and pa and pa not in seen_target_alnum:
            seen_target_alnum.add(pa)
            shingle_targets.append((word_shingles(prob), pa))

    matched_hashes: set[str] = set()

    # 1. Exact Polaris test tasks from the frozen manifest.
    for tid, expected_hash in POLARIS_TEST_TASK_HASHES.items():
        idx = _polaris_index_from_id(tid)
        if idx is not None and 0 <= idx < len(polaris_rows):
            prob = str(polaris_rows[idx].get("problem") or "")
            if alnum_sha256(prob) == expected_hash:
                matched_hashes.add(expected_hash)
            _add_forbidden_text(prob, include_in_shingles=True)

    # 2. All AIME 2024 + AIME 2025 problems (kept strictly out of training).
    for row in (*aime24_rows, *aime25_rows):
        prob = str(row.get("problem") or "").strip()
        h = alnum_sha256(prob)
        if h in AIME_TEST_TASK_HASHES.values():
            matched_hashes.add(h)
        _add_forbidden_text(prob, include_in_shingles=True)

    # 3. All MATH-500 problems (exact + alnum exclusion, matching polaris_math_rl.py).
    math500_norm: set[str] = set()
    math500_alnum: set[str] = set()
    for row in math500_rows:
        prob = str(row.get("problem") or "")
        math500_norm.add(norm_problem(prob))
        math500_alnum.add(alnum_problem(prob))
        _add_forbidden_text(prob, include_in_shingles=False)

    # 4. Any extra forbidden prompts (e.g., from sibling eval JSONLs during local checks).
    for prob in extra_forbidden_prompts:
        h = alnum_sha256(prob)
        if h in FROZEN_TEST_ALNUM_SHA256S:
            matched_hashes.add(h)
        _add_forbidden_text(prob, include_in_shingles=True)

    # 5. Also exclude the 100-item polaris_heldout pools used by inkling-experiments.
    # Reconstructed deterministically with seed=42 over ("2/8","3/8","4/8") and ("1/8",).
    if exclude_heldout_pools:
        for pool_diffs in (("2/8", "3/8", "4/8"), ("1/8",), ("2/8", "3/8", "4/8", "5/8")):
            pool_allowed = set(pool_diffs)
            pool_seen: set[str] = set()
            pool_items: list[tuple[str, str]] = []
            for idx, row in enumerate(polaris_rows):
                diff = str(row.get("difficulty") or "").strip()
                if diff not in pool_allowed:
                    continue
                prob = str(row.get("problem") or "")
                if not prob or len(prob) > 900:
                    continue
                pn = norm_problem(prob)
                pa = alnum_problem(prob)
                if pn in math500_norm or pa in math500_alnum or pa in pool_seen:
                    continue
                if parse_rational(row.get("answer")) is None:
                    continue
                pool_seen.add(pa)
                pool_items.append((f"polaris_{idx}", prob))
            random.Random(42).shuffle(pool_items)
            for tid, prob in pool_items[:100]:
                forbidden_ids.add(tid)
                _add_forbidden_text(prob, include_in_shingles=True)

    if verify_frozen_hashes and len(matched_hashes) != len(FROZEN_TEST_ALNUM_SHA256S):
        missing = len(FROZEN_TEST_ALNUM_SHA256S) - len(matched_hashes)
        raise RuntimeError(
            f"Frozen test split verification failed: {missing} of {len(FROZEN_TEST_ALNUM_SHA256S)} "
            "frozen test hashes were not matched in the loaded HuggingFace datasets."
        )

    return (
        forbidden_ids,
        forbidden_hashes,
        forbidden_norm,
        forbidden_alnum,
        shingle_targets,
        len(matched_hashes),
    )


def select_training_tasks_from_rows(
    polaris_rows: Sequence[dict[str, Any]],
    math500_rows: Sequence[dict[str, Any]],
    aime24_rows: Sequence[dict[str, Any]],
    aime25_rows: Sequence[dict[str, Any]],
    *,
    num_tasks: int = 800,
    difficulties: Sequence[str] = DEFAULT_DIFFICULTIES,
    seed: int = 42,
    max_problem_chars: int = 900,
    near_dup_jaccard: float = NEAR_DUP_JACCARD_THRESHOLD,
    extra_forbidden_ids: Sequence[str] = (),
    extra_forbidden_prompts: Sequence[str] = (),
    verify_frozen_hashes: bool = True,
    exclude_heldout_pools: bool = True,
) -> tuple[list[dict[str, Any]], SelectionStats]:
    """Select clean Polaris exact-rational tasks stratified evenly across ``difficulties``.

    Guarantees 0 exact and 0 near-duplicate overlap with the 172 frozen test tasks, all of
    AIME 2024+2025, MATH-500, and the 100-item ``polaris_heldout`` pools.
    """
    (
        forbidden_ids,
        forbidden_hashes,
        forbidden_norm,
        forbidden_alnum,
        shingle_targets,
        verified_hashes,
    ) = _build_forbidden_corpus(
        polaris_rows,
        math500_rows,
        aime24_rows,
        aime25_rows,
        extra_forbidden_ids=extra_forbidden_ids,
        extra_forbidden_prompts=extra_forbidden_prompts,
        verify_frozen_hashes=verify_frozen_hashes,
        exclude_heldout_pools=exclude_heldout_pools,
    )

    allowed = set(difficulties)
    seen_alnum: set[str] = set()
    by_diff: dict[str, list[dict[str, Any]]] = {d: [] for d in difficulties}
    excluded_exact = 0
    excluded_near_dup = 0
    max_kept_jaccard = 0.0

    for idx, row in enumerate(polaris_rows):
        diff = str(row.get("difficulty") or "").strip()
        if diff not in allowed:
            continue
        prob = str(row.get("problem") or "")
        if not prob or len(prob) > max_problem_chars:
            continue
        gold = parse_rational(row.get("answer"))
        if gold is None:
            continue

        tid = f"polaris_{idx}"
        pn = norm_problem(prob)
        pa = alnum_problem(prob)
        ph = alnum_sha256(prob)
        if (
            tid in forbidden_ids
            or ph in forbidden_hashes
            or pn in forbidden_norm
            or pa in forbidden_alnum
        ):
            excluded_exact += 1
            continue
        if pa in seen_alnum:
            continue

        sh = word_shingles(prob)
        worst_j = 0.0
        is_near_dup = False
        for target_sh, target_alnum in shingle_targets:
            j = jaccard_similarity(sh, target_sh)
            if j > worst_j:
                worst_j = j
            if j >= near_dup_jaccard:
                is_near_dup = True
                break
            if (
                len(pa) >= NEAR_DUP_SUBSTRING_MIN_LEN
                and len(target_alnum) >= NEAR_DUP_SUBSTRING_MIN_LEN
                and (pa in target_alnum or target_alnum in pa)
            ):
                is_near_dup = True
                break
        if is_near_dup:
            excluded_near_dup += 1
            continue

        seen_alnum.add(pa)
        if worst_j > max_kept_jaccard:
            max_kept_jaccard = worst_j
        by_diff[diff].append(
            {
                "id": tid,
                "problem": prob,
                "answer_raw": str(row["answer"]),
                "gold_num": gold.numerator,
                "gold_den": gold.denominator,
                "difficulty": diff,
                "level": 5,
                "subject": f"diff_{diff.replace('/', '_of_')}",
                "split": "polaris_observer_train",
            }
        )

    total_candidates = sum(len(v) for v in by_diff.values())
    if num_tasks > total_candidates:
        raise ValueError(
            f"Requested num_tasks={num_tasks}, but only {total_candidates} clean tasks exist"
        )

    rng = random.Random(seed)
    for d in difficulties:
        rng.shuffle(by_diff[d])

    # Stratified allocation across difficulties (balanced per band), then deterministic interleave.
    per_diff = num_tasks // len(difficulties)
    remainder = num_tasks % len(difficulties)
    selected_groups: list[list[dict[str, Any]]] = []
    leftovers: list[dict[str, Any]] = []
    for i, d in enumerate(difficulties):
        quota = per_diff + (1 if i < remainder else 0)
        take = min(quota, len(by_diff[d]))
        selected_groups.append(by_diff[d][:take])
        leftovers.extend(by_diff[d][take:])

    # Round-robin interleave across difficulty bands so partial runs stay balanced.
    selected: list[dict[str, Any]] = []
    longest = max((len(g) for g in selected_groups), default=0)
    for pos in range(longest):
        for group in selected_groups:
            if pos < len(group):
                selected.append(group[pos])
    if len(selected) < num_tasks:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: num_tasks - len(selected)])

    # Final fail-closed safety assertion on selected IDs and hashes.
    for item in selected:
        assert item["id"] not in FROZEN_TEST_TASK_IDS
        assert alnum_sha256(item["problem"]) not in FROZEN_TEST_ALNUM_SHA256S

    counts = dict(sorted(Counter(it["difficulty"] for it in selected).items()))
    stats = SelectionStats(
        total_candidates=total_candidates,
        selected_count=len(selected),
        excluded_exact=excluded_exact,
        excluded_near_dup=excluded_near_dup,
        selected_by_difficulty=counts,
        max_shingle_jaccard_vs_forbidden=round(max_kept_jaccard, 4),
        verified_frozen_hashes=verified_hashes,
    )
    return selected, stats


def load_training_tasks(
    *,
    num_tasks: int = 800,
    difficulties: Sequence[str] = DEFAULT_DIFFICULTIES,
    seed: int = 42,
    max_problem_chars: int = 900,
) -> tuple[list[dict[str, Any]], SelectionStats]:
    """Load Polaris, MATH-500, and AIME 24/25 from HuggingFace and return clean train tasks."""
    from datasets import load_dataset

    polaris = load_dataset("POLARIS-Project/Polaris-Dataset-53K", split="train")
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    aime24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    aime25 = load_dataset("math-ai/aime25", split="test")
    return select_training_tasks_from_rows(
        polaris,
        math500,
        aime24,
        aime25,
        num_tasks=num_tasks,
        difficulties=difficulties,
        seed=seed,
        max_problem_chars=max_problem_chars,
        verify_frozen_hashes=True,
    )


# --- Stateless run_python subprocess sandbox -------------------------------------------------


def _truncate_output(text: str, max_output_chars: int) -> str:
    if len(text) <= max_output_chars:
        return text
    suffix = "\n... [truncated]"
    if max_output_chars <= len(suffix):
        return text[:max_output_chars]
    return text[: max_output_chars - len(suffix)] + suffix


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.pid is None or proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def execute_python_code(
    code: str,
    timeout_s: float = 3.0,
    max_output_chars: int = 1500,
) -> tuple[str, bool]:
    """Run Python 3 code in an isolated stateless subprocess with process-group timeout."""
    if not isinstance(code, str) or not code.strip():
        return ("error: code must be a non-empty string", True)
    if len(code) > MAX_CODE_CHARS:
        return (
            f"error: code exceeds maximum length of {MAX_CODE_CHARS} characters "
            f"(got {len(code)})",
            True,
        )

    tmpdir = tempfile.mkdtemp(prefix="tir_py_")
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            code,
            cwd=tmpdir,
            start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={"PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin"},
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except TimeoutError:
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    await proc.wait()
                except Exception:  # noqa: BLE001
                    pass
            return (f"error: execution timed out after {timeout_s:.1f}s", True)
        except asyncio.CancelledError:
            _kill_process_group(proc)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001
                pass
            raise

        stdout_s = stdout_b.decode("utf-8", errors="replace")
        stderr_s = stderr_b.decode("utf-8", errors="replace")
        is_error = proc.returncode != 0

        parts: list[str] = []
        if stdout_s:
            parts.append(stdout_s.rstrip("\n"))
        if stderr_s:
            if parts:
                parts.append(f"[stderr]\n{stderr_s.rstrip(chr(10))}")
            else:
                parts.append(stderr_s.rstrip("\n"))
        combined = "\n".join(parts)

        if not combined:
            if is_error:
                combined = f"error: process exited with status {proc.returncode}"
            else:
                combined = "(no output — remember to use print())"
        return (_truncate_output(combined, max_output_chars), is_error)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --- Thinking-preserving message serialization & truncated-turn recovery ---------------------


def serialize_parsed_assistant_message(parsed_msg: Message) -> dict[str, Any]:
    """Serialize a valid ``TmlV0Renderer.parse_response`` message preserving thinking & tools."""
    content = parsed_msg.get("content")
    if isinstance(content, list):
        serialized_content: Any = [dict(part) for part in content]
    else:
        serialized_content = content or ""

    out: dict[str, Any] = {"role": "assistant", "content": serialized_content}
    tool_calls = parsed_msg.get("tool_calls") or []
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ]
    else:
        out["tool_calls"] = None
    return out


def recover_truncated_turn(
    action_tokens: Sequence[int], renderer: ObserverRenderer
) -> tuple[dict[str, Any], str, int, bool]:
    """Recover structured thinking and partial text from a truncated/malformed Inkling turn.

    Parses ``tml_v0`` special token IDs directly so literal special tokens never leak into
    plain text when re-rendered for the observer.

    Returns ``(message_dict, answer_text, thinking_chars, truncated_thinking)``.
    """
    tok = renderer._tokenizer
    sp_thinking = renderer._content_thinking
    sp_text = renderer._content_text
    sp_end = renderer._end_message
    sp_end_sampling = renderer._end_sampling
    sp_model = renderer._message_model

    parts: list[dict[str, str]] = []
    mode: str | None = None
    buf: list[int] = []

    def _flush() -> None:
        nonlocal buf
        if mode in ("thinking", "text") and buf:
            decoded = renderer.decode(buf)
            if mode == "thinking":
                parts.append({"type": "thinking", "thinking": decoded})
            else:
                parts.append({"type": "text", "text": decoded})
        buf = []

    for token_id in action_tokens:
        if token_id == sp_thinking:
            _flush()
            mode = "thinking"
        elif token_id == sp_text:
            _flush()
            mode = "text"
        elif token_id in (sp_end, sp_end_sampling, sp_model):
            _flush()
            mode = None
        elif tok.is_special_token(token_id):
            _flush()
            mode = "other"
        elif mode in ("thinking", "text"):
            buf.append(int(token_id))
    _flush()

    thinking_chars = sum(len(p["thinking"]) for p in parts if p["type"] == "thinking")
    answer_text = "".join(p["text"] for p in parts if p["type"] == "text")
    truncated_thinking = thinking_chars > 0 and not answer_text.strip()

    content: Any = parts if parts else ""
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "tool_calls": None,
        "truncated": True,
    }
    return msg, answer_text, thinking_chars, truncated_thinking


def _thinking_chars_of(msg: Message) -> int:
    content = msg.get("content")
    if not isinstance(content, list):
        return 0
    return sum(
        len(str(part.get("thinking", "")))
        for part in content
        if isinstance(part, dict) and part.get("type") == "thinking"
    )


# --- Single rollout execution ----------------------------------------------------------------


async def record_single_rollout(
    item: dict[str, Any],
    attempt_idx: int,
    sampling_client: Any,
    renderer: ObserverRenderer,
    *,
    max_tokens: int = 3072,
    max_turns: int = 4,
    temperature: float = 1.0,
    python_timeout_s: float = 3.0,
    tool_executor: Any = execute_python_code,
) -> dict[str, Any]:
    """Run one multi-turn ``run_python`` TIR rollout and preserve full thinking + tool turns."""
    gold = Fraction(item["gold_num"], item["gold_den"])
    prefix = task_prefix(max_turns)
    user_content = item["problem"] + TIR_USER_SUFFIX
    context: list[Message] = [*prefix, {"role": "user", "content": user_content}]
    transcript: list[dict[str, Any]] = [{"role": "user", "content": user_content}]

    stop_sequences = renderer.stop_sequences
    total_ob_tokens = 0
    total_ac_tokens = 0
    total_thinking_chars = 0
    tool_calls_count = 0
    tool_errors = 0
    turn_idx = 0
    hit_max_tokens = False
    hit_max_turns = False
    last_parse_ok = False
    last_truncated_thinking = False
    last_answer_text = ""
    scores: dict[str, float] = {
        "correct": 0.0,
        "format_ok": 0.0,
        "outcome": 0.0,
        "success": 0.0,
        "shaped_reward": 0.0,
    }

    for _ in range(max_turns):
        turn_idx += 1
        prompt = renderer._cookbook.build_generation_prompt(list(context), effort=renderer.effort)
        total_ob_tokens += prompt.length

        response = await sampling_client.sample_async(
            prompt=prompt,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop_sequences,
            ),
        )
        seq = response.sequences[0]
        action_tokens = list(seq.tokens)
        total_ac_tokens += len(action_tokens)
        if len(action_tokens) >= max_tokens:
            hit_max_tokens = True

        parsed_msg, termination = renderer._cookbook.parse_response(action_tokens)
        parse_ok = termination != ParseTermination.MALFORMED
        last_parse_ok = parse_ok

        # Case 1: Truncated / malformed turn -> recover thinking cleanly and end episode.
        if not parse_ok:
            rec_msg, answer_text, t_chars, trunc_think = recover_truncated_turn(
                action_tokens, renderer
            )
            total_thinking_chars += t_chars
            last_truncated_thinking = trunc_think
            last_answer_text = answer_text
            transcript.append(rec_msg)
            scores = grade_math_answer(answer_text, gold)
            break

        total_thinking_chars += _thinking_chars_of(parsed_msg)
        answer_text = get_text_content(parsed_msg)
        serialized = serialize_parsed_assistant_message(parsed_msg)
        tool_calls = parsed_msg.get("tool_calls") or []

        # Case 2: Tool call turn.
        if tool_calls:
            transcript.append(serialized)
            if turn_idx < max_turns:
                context.append(parsed_msg)
                for tc in tool_calls:
                    tname = tc.function.name
                    if tname != "run_python":
                        tool_errors += 1
                        tool_out = (
                            f"error: unknown tool {tname!r}; only 'run_python' is available"
                        )
                    else:
                        try:
                            args = json.loads(tc.function.arguments)
                        except json.JSONDecodeError as exc:
                            tool_errors += 1
                            tool_out = f"error: invalid JSON arguments ({exc.msg})"
                        else:
                            if not isinstance(args, dict) or not isinstance(args.get("code"), str):
                                tool_errors += 1
                                tool_out = (
                                    "error: arguments must be a JSON object with a string "
                                    "'code' field"
                                )
                            else:
                                tool_calls_count += 1
                                tool_out, is_err = await tool_executor(
                                    args["code"], timeout_s=python_timeout_s
                                )
                                if is_err:
                                    tool_errors += 1

                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "name": tname,
                        "tool_call_id": tc.id,
                        "content": tool_out,
                    }
                    context.append(tool_msg)  # type: ignore[arg-type]
                    transcript.append(tool_msg)
                continue

            # Exhausted max_turns on a tool-call turn with no final answer.
            hit_max_turns = True
            last_answer_text = ""
            scores = {
                "correct": 0.0,
                "format_ok": 0.0,
                "outcome": 0.0,
                "success": 0.0,
                "shaped_reward": 0.0,
            }
            break

        # Case 3: Final answer turn (no tool calls).
        last_answer_text = answer_text
        transcript.append(serialized)
        scores = grade_math_answer(answer_text, gold)
        break

    if hit_max_turns:
        stop_reason = "max_turns"
    elif hit_max_tokens or not last_parse_ok:
        stop_reason = "length"
    else:
        stop_reason = "completed"

    full_scores: dict[str, float] = {
        **scores,
        "used_python": 1.0 if tool_calls_count > 0 else 0.0,
        "tool_calls_count": float(tool_calls_count),
        "tool_errors": float(tool_errors),
        "num_turns": float(turn_idx),
        "hit_max_turns": 1.0 if hit_max_turns else 0.0,
        "output_tokens": float(total_ac_tokens),
        "thinking_chars": float(total_thinking_chars),
    }

    return {
        "task_id": item["id"],
        "attempt": attempt_idx,
        "split": item["split"],
        "level": item["level"],
        "episode_type": item["subject"],
        "prompt": item["problem"],
        "gold_answer": item["answer_raw"],
        "effort": renderer.effort,
        "max_tokens": max_tokens,
        "max_turns": max_turns,
        "stop_reason": stop_reason,
        "parse_ok": last_parse_ok,
        "truncated_thinking": last_truncated_thinking,
        "hit_max_turns": hit_max_turns,
        "graded_by_env": True,
        "thinking_preserved": True,
        "input_tokens": total_ob_tokens,
        "output_tokens": total_ac_tokens,
        "num_turns": turn_idx,
        "thinking_chars": total_thinking_chars,
        "scores": full_scores,
        "messages": transcript,
    }


def _load_completed_keys(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done.add((str(row["task_id"]), int(row["attempt"])))
    return done


async def record_rollout_dataset(
    tasks: Sequence[dict[str, Any]],
    *,
    out_path: Path,
    model_path: str | None = None,
    effort: float = EFFORT,
    attempts: int = 2,
    max_tokens: int = 3072,
    max_turns: int = 4,
    temperature: float = 1.0,
    max_concurrent: int = 12,
    python_timeout_s: float = 3.0,
    resume: bool = True,
) -> dict[str, Any]:
    """Record ``len(tasks) * attempts`` rollouts with streaming JSONL flush and resume."""
    if not MODEL.endswith(":free"):
        raise RuntimeError("only the free Inkling-2-Mini model is allowed")

    renderer = ObserverRenderer(effort=effort)
    service = tinker.ServiceClient()
    if model_path:
        sampling_client = await service.create_sampling_client_async(
            model_path=model_path, base_model=MODEL
        )
    else:
        sampling_client = await service.create_sampling_client_async(base_model=MODEL)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = _load_completed_keys(out_path) if resume else set()
    pending = [
        (item, attempt)
        for item in tasks
        for attempt in range(attempts)
        if (str(item["id"]), attempt) not in completed_keys
    ]
    logger.info(
        "Recording %d pending rollouts (%d already done) -> %s",
        len(pending),
        len(completed_keys),
        out_path,
    )

    sem = asyncio.Semaphore(max_concurrent)
    write_lock = asyncio.Lock()
    t0 = time.monotonic()
    recorded = 0
    correct = 0
    completed = 0
    with_thinking = 0
    mode = "a" if (resume and out_path.exists()) else "w"

    with out_path.open(mode, encoding="utf-8") as handle:
        failed = 0

        async def _worker(item: dict[str, Any], attempt: int) -> None:
            nonlocal recorded, correct, completed, with_thinking, failed
            row: dict[str, Any] | None = None
            async with sem:
                for retry in range(3):
                    try:
                        row = await record_single_rollout(
                            item,
                            attempt,
                            sampling_client,
                            renderer,
                            max_tokens=max_tokens,
                            max_turns=max_turns,
                            temperature=temperature,
                            python_timeout_s=python_timeout_s,
                        )
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        if retry == 2:
                            logger.warning(
                                "Skipping %s attempt %d after 3 failures: %s: %s",
                                item["id"],
                                attempt,
                                type(exc).__name__,
                                str(exc)[:200],
                            )
                            failed += 1
                            return
                        await asyncio.sleep(2.0 * (2**retry))
            assert row is not None
            async with write_lock:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                recorded += 1
                correct += int(row["scores"]["outcome"] == 1.0)
                completed += int(row["stop_reason"] == "completed")
                with_thinking += int(row["thinking_chars"] > 0)
                if recorded % 40 == 0 or (recorded + failed) == len(pending):
                    elapsed = time.monotonic() - t0
                    rate = recorded / max(elapsed, 1e-6)
                    logger.info(
                        "[%d/%d] failed=%d elapsed=%.1fs rate=%.2f rollouts/s correct=%.1f%% "
                        "completed=%.1f%% has_thinking=%.1f%%",
                        recorded,
                        len(pending),
                        failed,
                        elapsed,
                        rate,
                        100.0 * correct / recorded,
                        100.0 * completed / recorded,
                        100.0 * with_thinking / recorded,
                    )

        await asyncio.gather(*(_worker(item, attempt) for item, attempt in pending))

    wall = time.monotonic() - t0
    return {
        "model": model_path or MODEL,
        "effort": effort,
        "tasks": len(tasks),
        "attempts": attempts,
        "already_done": len(completed_keys),
        "newly_recorded": recorded,
        "failed": failed,
        "correct_rate": round(correct / max(recorded, 1), 4),
        "completed_rate": round(completed / max(recorded, 1), 4),
        "thinking_present_rate": round(with_thinking / max(recorded, 1), 4),
        "wall_s": round(wall, 1),
        "out_path": str(out_path),
    }
