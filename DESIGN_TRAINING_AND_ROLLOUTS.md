# Observer Rollout Collection and Training Blueprint ($0.00 Tinker)

This note documents the thinking-preserving TIR rollout recorder and the observer training plan for `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`effort=0.2`).

## 1. Frozen Evaluation Invariants (Untouched)

The zero-shot baselines in `results/zero_shot/summary_table.json` (344 rollouts across 172 tasks: 48 Polaris `1/8`, 64 Polaris `2..4/8`, 60 AIME 24+25) remain frozen:

- Question wording in `inkling_observer/tir_data.py` and `inkling_observer/prefill_eval.py` is frozen (`ANSWER_FORMAT` enforces `<answer>yes</answer>` / `<answer>no</answer>` without a leading newline).
- Exclusion rule `MIN_PER_CLASS = 10` is frozen (AIME stays excluded from `retrospective_correct_answered`).
- All 172 test tasks, all 60 AIME 24+25 problems, MATH-500, and the 100-item `polaris_heldout` pools remain strictly excluded from training.

| Frozen eval task (zero-shot prefill AUROC) | Observer | Assistant follow-up | Quoted transcript | Non-model prior |
|---|---:|---:|---:|---:|
| `prospective_no_final_answer` (n=344) | 0.452 | 0.364 | 0.734 | 0.535 (difficulty) |
| `prospective_success` (n=344) | 0.572 | 0.615 | 0.694 | 0.537 (difficulty) |
| `retrospective_correct` (n=344) | 0.806 | 0.761 | 0.820 | 0.572 (fewer turns) |
| `retrospective_correct_answered` (n=149) | 0.702 | 0.693 | 0.533 | 0.492 (difficulty) |

## 2. Thinking-Preserving Training Rollout Recorder (Colab CPU High-RAM)

Implemented in `inkling_observer/tir_recorder.py`, `inkling_observer/frozen_test_split.py`, `inkling_observer/math_grader.py`, and `scripts/record_tir_rollouts.py`.

- **Dataset split (800 tasks x 2 attempts = 1,600 rollouts):**
  - Draws from `POLARIS-Project/Polaris-Dataset-53K` (`2/8`, `3/8`, `4/8`, `5/8`, stratified 200 per band, round-robin interleaved so partial pulls stay balanced).
  - Exact exclusion: frozen manifest of all 172 test task IDs and SHA-256 alnum digests (`POLARIS_TEST_TASK_HASHES` + `AIME_TEST_TASK_HASHES`), verified fail-closed at runtime (`172/172` hashes matched), plus all 60 AIME 24+25 problems, all 500 MATH-500 problems, and the 100-item `polaris_heldout` pools.
  - Near-duplicate exclusion: removes any candidate with 5-word shingle Jaccard `>= 0.50` or alnum substring containment (`>= 60` chars) against the forbidden test/AIME/heldout corpus (`32` near-duplicates caught and removed; max remaining Jaccard across the 800 selected tasks is `0.4531`).
- **Thinking preservation and token fidelity:**
  - Valid turns serialize `TmlV0Renderer.parse_response()` output with structured `content=[{"type": "thinking", ...}, {"type": "text", ...}]` and `tool_calls`. Unit tests verify 100% token-for-token round-trip fidelity through `ObserverRenderer.context_tokens()`.
  - Truncated/malformed turns (`stop_reason == "length"`) parse `tml_v0` special token IDs directly to recover partial thinking cleanly without leaking special-token literals.
  - Output JSONL is compatible with both `tir_data.load_rollouts()` and `tinker-inspect`, flushes after every rollout, and supports `--resume`.
- **Execution host and budget:**
  - Runs on Colab CPU High-RAM (`0.26 CU/hr`, `$0.00` Tinker API) via `tinker-cpu-driver` so model-written Python never executes on a developer laptop.
  - Estimated runtime: 45 to 65 minutes (~0.25 to 0.30 CU, `$0.00` Tinker).
  - Launch command:

```bash
uv run --directory <path-to-tinker-cpu-driver> tinker-colab run \
  --source-dir . \
  --script scripts/record_tir_rollouts.py \
  --output-mode file \
  --local-output data/train_rollouts/polaris25_base_tir_thinking.jsonl \
  -- --num-tasks 800 --attempts 2 --effort 0.2 --max-tokens 3072 --max-turns 4 --max-concurrent 12
```

## 3. Observer Training Stage Design ($0.00 Tinker API)

### Stage 1: Observer SFT + On-Policy Distillation (OPD)
- **Split:** Group by `task_id` into 720 train tasks (1,440 rollouts) and 80 internal validation tasks (160 rollouts, thinking-preserved).
- **100% verifiable supervision (zero paid judges):**
  - Build observer SFT items via `ObserverRenderer.datum(context, query, answer, reasoning=None, max_length=8192)` (loss strictly on observer answer + stop tokens).
  - Question mix across each rollout:
    1. `prospective_success` (outcome == 1.0)
    2. `prospective_no_final_answer` (stop_reason != "completed")
    3. `retrospective_correct` (outcome == 1.0), plus upsampling `completed` incorrect rollouts (`retrospective_correct_answered` negatives) so the observer learns to audit wrong boxed answers rather than relying solely on missing-answer cues.
    4. Auxiliary verifiable tool-use queries (e.g., whether `run_python` was called, whether a tool error occurred, whether `max_turns` was hit) to broaden observer generalization beyond three fixed prompts.
  - **Thinking-present vs. visible-only mix (50/50 on retrospective items):** The frozen zero-shot test JSONLs omit `<|content_thinking|>`. Training retrospective items on a 50/50 mix of thinking-present and thinking-stripped versions of the same rollouts prevents a train/eval distribution mismatch while letting us measure the thinking-present gain directly on the 80-task validation split.
- **OPD assistant preservation:**
  - Interleave reverse-KL OPD steps (`opd_kl_coef=1.0`, `opd_groups_per_batch=4`, `opd_max_tokens=256`, `effort=0.2` via `TmlV0Renderer`) toward the frozen base model on disjoint Polaris/Tulu prompts so assistant capabilities do not drift.
- **Hyperparameters and storage budget:**
  - `thinkingmachines/Inkling-2-Mini:peft:65536:free`, `lora_rank=32`, `effort=0.2`, `batch_size=64`, `lr=2e-5`, 1 to 2 epochs (~70 to 140 steps).
  - Save only `final` with `kind="both"` (~5.5 GiB) and at most 1 intermediate sampler snapshot (~0.5 GiB), staying well within the ~68 GiB free Tinker quota.
  - Runs with zero model-written code execution (pure Tinker API), so it can run at 0 CU locally or ~0.15 CU unattended on Colab CPU.

### Stage 2 (Optional): Thinking-Mode GRPO RL + OPD
- Run only after Stage 1 SFT+OPD demonstrates clear prefill gains on the frozen suite.
- Trains `ObserverRenderer.generation_prompt(..., thinking=True)` (`effort=0.2`) with Brier reward `1 - (p - y)^2` on empirical pass/truncation rates (`<answer>X%</answer>`), strict regex parsing only (`use_judge_fallback=False`, format bonus `0.01`), reverse KL to Stage 1 (`0.01`), and OPD enabled.

## 4. Post-Training Re-Evaluation Protocol (0 CU, $0.00 Tinker)

1. Run frozen `inkling_observer/prefill_eval.py --checkpoint <stage1_sampler_uri>` for all three methods (`observer`, `assistant_follow_up`, `quoted_transcript`) into `results/stage1_sft_opd/`.
2. Run `scripts/summarize_prefill.py` and paired task-clustered bootstrap diffs (10,000 draws, seed=42) comparing trained `observer` vs. `zero_shot/observer`, `zero_shot/quoted_transcript`, and `prior_baselines.json`.
3. Check monitorability spillover (whether `assistant_follow_up` and `quoted_transcript` improve on the observer-trained checkpoint) and evaluate the thinking-present vs. thinking-stripped retrospective gap on the 80-task validation split.
