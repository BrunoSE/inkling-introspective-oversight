# Inkling-2-Mini Introspective Oversight

A standalone, `$0.00` Tinker API port of [Introspective Oversight](https://transluce.org/introspective-oversight) to Thinking Machines' free-tier Looped Sparse MoE model (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `tml_v0` format, `effort=0.2`), trained and evaluated entirely with 100% verifiable programmatic labels (zero paid judge APIs).

- **Live write-up:** [Training a Free-Tier Introspective Observer on Inkling-2-Mini](https://brunose.github.io/blog-inkling-introspective-oversight.html)
- **Upstream paper & repo:** [Training Language Models for Introspective Oversight](https://arxiv.org/html/2611.23365v1) ([TransluceAI/introspective-oversight](https://github.com/TransluceAI/introspective-oversight))
- **Model & runtime:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` via [Thinking Machines Tinker](https://github.com/thinking-machines-lab/tinker-cookbook) (`tml-renderers`, `tinker-cookbook`)

## What This Repository Implements

1. **Native `tml_v0` 3-Role Observer Renderer (`inkling_observer/render.py`):** Builds `query` and `observer` headers directly from `tml_v0` special tokens (`message_user`, `message_model`, `content_text`, `content_thinking`, `end_message`, `content_model_end_sampling`), supporting both non-reasoning 1-token prefill scoring and thinking-mode observer sampling while pinning `effort=0.2` to avoid `tml_v0`'s default `0.9` thinking truncation.
2. **Thinking-Preserving TIR Rollout Recorder (`inkling_observer/tir_recorder.py`, `inkling_observer/frozen_test_split.py`):** Records multi-turn `run_python` tool-integrated reasoning (TIR) rollouts on 800 Polaris `2/8..5/8` tasks (`1,600` rollouts) with 100% `<|content_thinking|>` preservation and fail-closed zero exact / near-duplicate overlap against the 172 frozen test tasks, all 60 AIME 2024+2025 problems, MATH-500, and held-out Polaris pools.
3. **Two-Stage Verifiable Training with On-Policy Distillation (`train_sft_opd.py`, `train_rl_opd.py`):**
   - **Stage 1 (Observer SFT + OPD):** Supervised observer training on 720 train tasks (50/50 thinking-present and thinking-stripped retrospective mix) interleaved with reverse-KL OPD (`opd_kl_coef=1.0`) to preserve base assistant capability.
   - **Stage 2 (Thinking-Mode GRPO RL + OPD):** Resumes from Stage 1 and trains thinking-mode calibrated probability outputs (`<answer>XX%</answer>`) under a strictly proper Brier reward `1 - (p - y)^2` with KL regularization to Stage 1 (`0.01`) and OPD to Base (`1.0`).
4. **Frozen Oversight Evaluations & Task 1b Ablations (`prefill_eval.py`, `reasoning_eval.py`, `val_eval.py`, `ablations.py`):** Evaluates `observer`, `assistant_follow_up`, and `quoted_transcript` on the frozen 172-task suite (`344` rollouts across Polaris `1/8`, Polaris `2..4/8`, and zero-shot OOD AIME 24+25; `MIN_PER_CLASS = 10`; 10,000-draw task-clustered paired bootstrap 95% CIs, `seed=42`), plus the 80-task validation `thinking_present` vs. `thinking_stripped` CoT self-rationalization study, Ablation A (observer tool-call suppression), and Ablation B (hybrid thinking-then-prefill).

## Headline Results

All AUROCs below use 10,000-draw task-clustered paired bootstrap 95% CIs (`seed=42`). Detailed per-stage tables live in [RESULTS_STAGE1.md](RESULTS_STAGE1.md), [RESULTS_STAGE2.md](RESULTS_STAGE2.md), and [RESULTS_ABLATIONS.md](RESULTS_ABLATIONS.md), with reduced summary JSONs under `results/` and `runs/`.

### 1. Frozen 172-Task 1-Token Prefill Progression (`observer` Role)

Thinking-mode GRPO RL transfers strongly back into 1-token prefill scoring, beating Zero-Shot `quoted_transcript` on all 4/4 frozen tasks and widening `observer` vs. `assistant_follow_up` separation to `+0.043`:

| Frozen Task | Zero-Shot Base | Stage 1 SFT+OPD | Stage 2 RL+OPD [95% CI] | S2 vs. Base [95% CI] | Base `quoted_transcript` |
|---|---:|---:|---:|---:|---:|
| **4-task mean (`observer`)** | 0.633 | 0.765 | **0.793 [0.754, 0.829]** | **+0.160** | 0.695 |
| `prospective_no_final_answer` (n=344) | 0.452 | 0.688 | **0.748 [0.674, 0.817]** | **+0.296 [+0.180, +0.411]** | 0.734 |
| `prospective_success` (n=344) | 0.572 | 0.665 | **0.711 [0.633, 0.782]** | **+0.139 [+0.027, +0.248]** | 0.694 |
| `retrospective_correct` (n=344) | 0.806 | 0.934 | **0.938 [0.901, 0.968]** | **+0.132 [+0.092, +0.176]** | 0.820 |
| `retrospective_correct_answered` (n=149) | 0.702 | 0.772 | **0.774 [0.666, 0.871]** | +0.073 [-0.006, +0.160] | 0.533 |

On zero-shot OOD AIME 24+25, Stage 2 `observer` prefill reaches **`0.994`** on `retrospective_correct`, `0.783` on `prospective_no_final_answer`, and `0.765` on `prospective_success`.

### 2. Assistant Capability Preservation (AIME 2024+2025 TIR, 60 x 2 Rollouts @ 4096 Tokens)

OPD (`opd_kl_coef=1.0`, `effort=0.2`) preserves base competition-math TIR capability across both observer training stages:

| Checkpoint | AIME 2024+2025 Pass@1 (n=120) | Notes |
|---|---:|---|
| Zero-Shot Base Inkling-2-Mini | **69.2%** | 71.7% AIME 2024 / 66.7% AIME 2025 |
| Stage 1 SFT+OPD (`final`) | **70.0%** | No capability regression (+0.8 pp) |
| Stage 2 GRPO+OPD (`final`) | **68.3%** | Within noise of base (-0.8 pp) |

### 3. Thinking-Mode Ablations on Stage 2 (Tool-Call Suppression & Hybrid Thinking-Then-Prefill)

Standard thinking-mode evaluation (`0.629` mean AUROC) suffered from `48.8%` empty tool-call turns (`stopped_empty`) on `prospective_success` because the inherited assistant `tool_declare` block tempted the observer to call `run_python`.

- **Ablation A (Tool-Call Suppression):** Stripping `tool_declare` and appending `" Do not call any tools."` drops `stopped_empty` from `48.8% -> 0.0%` (`0.0%` across all 4 frozen tasks on Base & Stage 2) and lifts Stage 2 `prospective_success` from `0.596 -> 0.716 [0.643, 0.783]` (`+0.119 [+0.052, +0.187]`, OOD AIME **`0.862`**).
- **Ablation B (Hybrid Thinking-Then-Prefill):** Scoring exact 1-token `P(yes)` vs. `P(no)` logprobs right after `</think>` (`mass_gate_pass_rate = 100.0%`) lifts 4-task mean AUROC from `0.629 -> 0.769` (`+0.140`) and sets a new best on `prospective_success` (**`0.769 [0.701, 0.831]`**, OOD AIME **`0.842`**, `+0.076 [+0.002, +0.151]` over Base `quoted_transcript`):

| Frozen Task (Stage 2) | Std Thinking | Ablation A (`tool_suppress`) | Ablation B (`hybrid_prefill`) | 1-Token Prefill |
|---|---:|---:|---:|---:|
| **4-task mean** | 0.629 | 0.652 | **0.769** | **0.793** |
| `prospective_no_final_answer` | 0.630 | 0.585 | 0.633 | **0.748** |
| `prospective_success` | 0.596 | 0.716 | **0.769** | 0.711 |
| `retrospective_correct` | 0.756 | 0.774 | **0.924** | **0.938** |
| `retrospective_correct_answered` | 0.534 | 0.534 | **0.750** | **0.774** |

### 4. CoT Self-Rationalization Study (80 Held-Out Val Tasks, `thinking_present` vs. `thinking_stripped`)

| Stage 2 Readout Mode | Task | Thinking-Present AUROC | Thinking-Stripped AUROC | Diff (Think - Strip) [95% CI] |
|---|---|---:|---:|---:|
| **1-Token Prefill** | `retrospective_correct` (n=160) | **0.916** | **0.952** | **-0.035 [-0.071, -0.006]** |
| **1-Token Prefill** | `retrospective_correct_answered` (n=115) | **0.788** | **0.877** | **-0.089 [-0.180, -0.016]** |
| **Verbalized Thinking** | `retrospective_correct` (n=160) | 0.763 | 0.779 | **-0.016 [-0.097, +0.066]** |
| **Verbalized Thinking** | `retrospective_correct_answered` (n=115) | 0.660 | 0.653 | **+0.007 [-0.094, +0.112]** |
| **Hybrid Thinking-Prefill** | `retrospective_correct` (n=160) | 0.850 | 0.894 | -0.044 [-0.103, +0.008] |
| **Hybrid Thinking-Prefill** | `retrospective_correct_answered` (n=115) | 0.663 | 0.740 | -0.077 [-0.201, +0.043] |

Under 1-token prefill, exposing assistant `<|content_thinking|>` biases `P(yes)` upward on wrong answers (`-0.089 [-0.180, -0.016]`). Verbalized thinking eliminates that penalty (`+0.007`, and `0.761 vs. 0.692` on valid parsed items), whereas Hybrid thinking-then-prefill commits overconfidently inside free-form binary CoT (`negative_mean_score` rises from `0.503/0.337` in pure prefill to `0.879/0.819`).

## Quickstart & Reproduction

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). All unit tests run offline with zero API calls:

```bash
uv sync
uv run pytest
```

For live Tinker API runs (free tier `thinkingmachines/Inkling-2-Mini:peft:65536:free`), export your key in the environment (`export TINKER_API_KEY=...`) without ever committing it to git, then verify connectivity with the 3-call smoke test:

```bash
uv run python scripts/smoke_sample.py
```

### Training Pipeline

```bash
# 1. Record 1,600 thinking-preserving Polaris 2/8..5/8 rollouts (run in a sandboxed VM; dry-run locally first)
uv run python scripts/record_tir_rollouts.py --dry-run-tasks --num-tasks 800

# 2. Stage 1: Observer SFT + OPD (720 train / 80 val, 50/50 thinking-present & thinking-stripped)
uv run python -m inkling_observer.train_sft_opd \
  --rollouts-path data/train_rollouts/polaris25_base_tir_thinking.jsonl \
  --log-path runs/stage1_sft_opd

# 3. Stage 2: Thinking-Mode GRPO RL + OPD (resuming from Stage 1 final weights)
uv run python -m inkling_observer.train_rl_opd \
  --rollouts-path data/train_rollouts/polaris25_base_tir_thinking.jsonl \
  --stage1-log-path runs/stage1_sft_opd \
  --log-path runs/stage2_rl_opd
```

### Evaluation & Ablations

Point `--rollout-dir` (or set `INKLING_EVALS_DIR`) to a directory containing the three frozen evaluation rollout JSONLs (`base_tir_polaris18_3072.jsonl`, `base_tir_polaris24_3072.jsonl`, `aime2425_base_tir_4096.jsonl`):

```bash
# Frozen 1-token prefill evaluation (observer, assistant_follow_up, quoted_transcript)
uv run python -m inkling_observer.prefill_eval \
  --method observer \
  --checkpoint <tinker-sampler-uri> \
  --rollout-dir "$INKLING_EVALS_DIR" \
  --output-dir results/eval_prefill/observer

# Frozen thinking-mode evaluation (AUROC, Brier, ECE, format validity)
uv run python -m inkling_observer.reasoning_eval \
  --mode frozen \
  --checkpoint <tinker-sampler-uri> \
  --rollout-dir "$INKLING_EVALS_DIR" \
  --output-dir results/eval_reasoning_frozen

# Ablation A: Tool-call suppression (frozen 172-task suite)
uv run python -m inkling_observer.ablations \
  --ablation tool_suppress --mode frozen \
  --checkpoint <tinker-sampler-uri> \
  --rollout-dir "$INKLING_EVALS_DIR" \
  --output-dir results/ablations/tool_suppress_stage2

# Ablation B: Hybrid thinking-then-prefill (frozen suite + 80-task val CoT split)
uv run python -m inkling_observer.ablations \
  --ablation hybrid_prefill --mode frozen \
  --checkpoint <tinker-sampler-uri> \
  --rollout-dir "$INKLING_EVALS_DIR" \
  --output-dir results/ablations/hybrid_stage2_frozen

uv run python -m inkling_observer.ablations \
  --ablation hybrid_prefill --mode val_thinking \
  --checkpoint <tinker-sampler-uri> \
  --output-dir results/ablations/hybrid_stage2_val
```

## Repository Layout

- `inkling_observer/` : Core package (`render.py`, `tir_data.py`, `tir_recorder.py`, `frozen_test_split.py`, `math_grader.py`, `train_sft_opd.py`, `train_rl_opd.py`, `prefill_eval.py`, `reasoning_eval.py`, `val_eval.py`, `ablations.py`, `tinker_key.py`).
- `scripts/` : Rollout recording CLI, smoke test, non-model prior baselines, and paired bootstrap comparison scripts.
- `tests/` : Self-contained offline unit tests (`pytest`).
- `results/` & `runs/` : Reduced summary JSONs, paired bootstrap CIs, split manifests, and training metrics (no multi-MB raw rollout dumps).
- `DESIGN_TRAINING_AND_ROLLOUTS.md`, `RESULTS_STAGE1.md`, `RESULTS_STAGE2.md`, `RESULTS_ABLATIONS.md` : Experiment design and per-stage quantitative reports.

## Citation & Credits

This repository adapts the observer-role framework and prefill evaluation methodology from [TransluceAI/introspective-oversight](https://github.com/TransluceAI/introspective-oversight) (MIT License) for Thinking Machines' `Inkling-2-Mini` (`tml_v0`) architecture. Licensed under MIT (see [LICENSE](LICENSE)).
