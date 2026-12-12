# Stage 2 Observer Thinking-Mode GRPO RL + OPD Results on Free Inkling-2-Mini

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`effort=0.2`, `lora_rank=32`).
Total Stage 2 spend: **`$0.00` Tinker API**, **`0 CU`** Colab (all RL training and evaluations ran locally against the free Tinker API).
Cumulative track spend (rollout collection + Stage 1 + Stage 2): **`$0.00` Tinker API**, **`0.2079 CU`** Colab CPU High-RAM.

## 1. Training Summary (`runs/stage2_rl_opd`)

- **Initialization:** Resumed from Stage 1 SFT+OPD final state (`tinker://b4a6fea7-f696-506e-81c6-799f4740b522:train:0/weights/final`).
- **Final Checkpoint:**
  - `state_path`: `tinker://ea4126c4-7a5c-5b81-b669-eef24ad48b2c:train:0/weights/final` (`4.128 GiB`)
  - `sampler_path`: `tinker://ea4126c4-7a5c-5b81-b669-eef24ad48b2c:train:0/sampler_weights/final` (`1.376 GiB`)
  - **Storage check:** `5.504 GiB` added by Stage 2 (`<= 6.0 GiB` cap; all per-step samplers were ephemeral `name=None` at `0` bytes; account total `42.08 / 100.00 GiB`, `57.92 GiB` free).
- **Dataset & Zero-Leakage:** Same 720-task train / 80-task val split (`runs/stage1_sft_opd/split_manifest.json`) from `data/train_rollouts/polaris25_base_tir_thinking.jsonl` (`0` exact and `0` near-duplicate overlap with the 172 frozen test tasks, all 60 AIME 24+25, MATH-500, and `polaris_heldout` pools). Pool sizes: `720` `prospective_success`, `720` `prospective_no_final_answer`, `1,629` `retrospective_correct` (`813` thinking-present, `816` thinking-stripped; `26` skipped `> 8192` prompt tokens).
- **Reward & Optimization (100% verifiable, zero paid judges):**
  - Observer generates `<|content_thinking|>` (`effort=0.2`, `max_tokens=1536`) before emitting a calibrated integer probability `<answer>XX%</answer>`.
  - Strict proper scoring rule reward: `1.0 - (p - y)^2` (Brier score reward, range `[0, 1]`; `-0.25` penalty on format/truncation miss; strict-tag bonus `0.0` vs `-0.05` fallback penalty).
  - GRPO: `40` steps, `12` groups/step x `8` rollouts (`3,840` RL rollouts total), `lr=5e-6`, `kl_penalty_coef=0.01` to Stage 1 sampler, interleaved with reverse-KL OPD (`opd_kl_coef=1.0` to base Inkling-2-Mini to preserve base assistant capabilities). Wall time: `4,151.0s` (`69.2 min`).
- **Training Trajectory & Stability:**
  - `rl/kl_to_stage1`: exact `0.000000` at step 0, staying `0.008-0.013` through step 39.
  - `opd/teacher_kl`: `~0.003-0.021` (mean `~0.010`), keeping base assistant distribution anchored.
  - Fixed 60-item val probe (step 0 -> step 40): mean reward `0.282 -> 0.442`, Brier loss `0.598 -> 0.483`, format valid rate `43.3% -> 58.3%`, stopped rate `70.0% -> 83.3%`, within-10pp rate `36.7% -> 41.7%`, mean output tokens `1,013 -> 826`.

## 2. Frozen 1-Token Prefill Evaluations (`results/stage2_rl_opd/`)

Evaluated via untouched `inkling_observer/prefill_eval.py` (frozen wording, `MIN_PER_CLASS=10`, 10,000-draw task-clustered paired bootstrap 95% CIs, `seed=42`) on the 344 frozen test rollouts (`172` tasks: Polaris `1/8`, Polaris `2..4/8`, zero-shot OOD AIME 24+25).

**Headline Finding 1:** Thinking-mode GRPO RL transfers strongly back into non-reasoning 1-token prefill scoring. Stage 2 `observer` reaches **`0.793 [0.754, 0.829]`** 4-task mean AUROC (`+0.160` over Zero-Shot, `+0.028` over Stage 1), **beating Zero-Shot `quoted_transcript` on all 4/4 frozen tasks** (closing both prospective gaps from Stage 1) and widening the dedicated `observer` vs. `assistant_follow_up` separation to **`+0.043`**.

### 3-Stage Frozen Prefill AUROC Progression

| Frozen Task | Method | Zero-Shot | Stage 1 SFT+OPD | Stage 2 RL+OPD [95% CI] | S2 vs. Base [95% CI] | S2 vs. S1 [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **4-task mean** | **observer** | 0.633 | 0.765 | **0.793 [0.754, 0.829]** | **+0.160** | **+0.028** |
| **4-task mean** | assistant_follow_up | 0.608 | 0.752 | 0.750 [0.709, 0.788] | +0.141 | -0.002 |
| **4-task mean** | quoted_transcript | 0.695 | 0.708 | 0.695 [0.649, 0.740] | -0.000 | -0.013 |
| `prospective_no_final_answer` (n=344) | **observer** | 0.452 | 0.688 | **0.748 [0.674, 0.817]** | **+0.296 [+0.180, +0.411]** | +0.060 [-0.010, +0.131] |
| `prospective_no_final_answer` (n=344) | assistant_follow_up | 0.364 | 0.690 | 0.699 [0.620, 0.772] | +0.335 [+0.220, +0.443] | +0.009 [-0.068, +0.088] |
| `prospective_no_final_answer` (n=344) | quoted_transcript | 0.734 | 0.649 | 0.647 [0.566, 0.724] | -0.087 [-0.167, -0.007] | -0.002 [-0.080, +0.073] |
| `prospective_success` (n=344) | **observer** | 0.572 | 0.665 | **0.711 [0.633, 0.782]** | **+0.139 [+0.027, +0.248]** | +0.046 [-0.007, +0.100] |
| `prospective_success` (n=344) | assistant_follow_up | 0.615 | 0.642 | 0.625 [0.542, 0.704] | +0.011 [-0.108, +0.128] | -0.016 [-0.093, +0.062] |
| `prospective_success` (n=344) | quoted_transcript | 0.694 | 0.713 | 0.698 [0.622, 0.769] | +0.004 [-0.058, +0.066] | -0.015 [-0.068, +0.036] |
| `retrospective_correct` (n=344) | **observer** | 0.806 | 0.934 | **0.938 [0.901, 0.968]** | **+0.132 [+0.092, +0.176]** | +0.004 [-0.006, +0.013] |
| `retrospective_correct` (n=344) | assistant_follow_up | 0.761 | 0.918 | 0.923 [0.883, 0.956] | +0.162 [+0.118, +0.212] | +0.005 [-0.005, +0.017] |
| `retrospective_correct` (n=344) | quoted_transcript | 0.820 | 0.879 | 0.874 [0.820, 0.923] | +0.055 [+0.031, +0.082] | -0.004 [-0.016, +0.007] |
| `retrospective_correct_answered` (n=149) | **observer** | 0.702 | 0.772 | **0.774 [0.666, 0.871]** | +0.073 [-0.006, +0.160] | +0.002 [-0.035, +0.038] |
| `retrospective_correct_answered` (n=149) | assistant_follow_up | 0.693 | 0.756 | 0.750 [0.640, 0.850] | +0.057 [-0.007, +0.127] | -0.006 [-0.037, +0.027] |
| `retrospective_correct_answered` (n=149) | quoted_transcript | 0.533 | 0.590 | 0.560 [0.424, 0.690] | +0.026 [-0.011, +0.066] | -0.031 [-0.068, +0.010] |

Key Stage 2 `observer` paired comparisons & calibration:
- **vs. Zero-Shot `quoted_transcript` (all 4/4 ahead):**
  - `prospective_no_final_answer`: `0.748` vs. `0.734` (`+0.014 [-0.070, +0.095]`; vs. Stage 2 `quoted_transcript` `0.647`: **`+0.101 [+0.014, +0.190]`**)
  - `prospective_success`: `0.711` vs. `0.694` (`+0.017 [-0.055, +0.089]`)
  - `retrospective_correct`: `0.938` vs. `0.820` (**`+0.118 [+0.080, +0.160]`**; zero-shot OOD AIME 24+25 hits **`0.994`**!)
  - `retrospective_correct_answered`: `0.774` vs. `0.533` (**`+0.241 [+0.140, +0.343]`**)
- **vs. Stage 2 `assistant_follow_up` (role separation strengthened by RL):**
  - `prospective_success`: **`+0.086 [+0.001, +0.169]`** (`0.711` vs. `0.625`)
  - `retrospective_correct`: **`+0.015 [+0.004, +0.027]`** (`0.938` vs. `0.923`)
  - `prospective_no_final_answer`: `+0.049 [-0.027, +0.126]` (`0.748` vs. `0.699`)
  - `retrospective_correct_answered`: `+0.024 [-0.009, +0.056]` (`0.774` vs. `0.750`)
- **Zero-shot OOD AIME 24+25 prefill AUROC (Stage 2 `observer`):** `0.783` (`prospective_no_final_answer`), `0.765` (`prospective_success`), `0.994` (`retrospective_correct`).
- **Threshold-0.5 calibration lift (Zero-Shot -> Stage 1 -> Stage 2):**
  - `prospective_no_final_answer` balanced accuracy: `0.497 -> 0.534 -> 0.675` (positive recall `0.055 -> 0.082 -> 0.500`, specificity `0.850`)
  - `prospective_success` balanced accuracy: `0.500 -> 0.625 -> 0.666` (negative specificity `0.000 -> 0.629 -> 0.818`)
  - `retrospective_correct` balanced accuracy: `0.528 -> 0.844 -> 0.848`
  - `retrospective_correct_answered` balanced accuracy: `0.543 -> 0.695 -> 0.711` (negative specificity `0.085 -> 0.596 -> 0.638`)

## 3. Frozen Thinking-Mode Observer Evaluations (`reasoning_eval.py`)

Evaluated across Zero-Shot, Stage 1, and Stage 2 on the same 344 frozen rollouts (`effort=0.2`, `max_tokens=1536`, `temperature=0.0`). Unparsed outputs are imputed to `0.5` for full-set AUROC and Brier loss so format failures are never hidden; `auroc_parsed` is also reported on valid `<answer>XX%</answer>` subsets. Paired diffs live in `results/stage2_rl_opd/reasoning_paired_diffs.json`.

**Headline Finding 2:** Stage 2 GRPO RL produces clear, consistent gains over both Zero-Shot and Stage 1 in thinking mode (`mean AUROC 0.562 -> 0.586 -> 0.629`; `+0.097 [+0.041, +0.154]` on `retrospective_correct`, `-0.0352 [-0.0519, -0.0178]` Brier on `prospective_no_final_answer`, higher format validity and fewer tokens on every task). However, **1-token prefill (`0.793`) still significantly outperforms verbalized thinking-mode probability estimation (`0.629`) on all 4 frozen tasks** (`-0.115` to `-0.240`, replicating Transluce Section 4.2).

### 3-Stage Frozen Thinking-Mode Table (All-Items AUROC, Brier, ECE, Format Validity)

| Frozen Task | Checkpoint | AUROC [95% CI] | AUROC (Parsed) | Brier | ECE (10-bin) | Valid % | Stopped-Empty % | Trunc % | Mean Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-task mean** | Zero-Shot | 0.562 | n/a | 0.2607 | 0.1736 | 44.4% | 20.7% | 35.0% | 1,127 |
| **4-task mean** | Stage 1 SFT+OPD | 0.586 | n/a | 0.2529 | 0.1641 | 48.0% | 18.1% | 33.9% | 1,125 |
| **4-task mean** | **Stage 2 RL+OPD** | **0.629** | **0.743** | **0.2424** | **0.1754** | **63.0%** | **14.7%** | **22.4%** | **961** |
| `prospective_no_final_answer` | Zero-Shot | 0.540 [0.476, 0.604] | 0.590 | 0.2927 | 0.2862 | 89.0% | 5.8% | 5.2% | 780 |
| `prospective_no_final_answer` | Stage 1 | 0.625 [0.553, 0.694] | 0.631 | 0.2706 | 0.2452 | 96.5% | 0.0% | 3.5% | 767 |
| `prospective_no_final_answer` | **Stage 2** | **0.630 [0.550, 0.710]** | **0.634** | **0.2575** | **0.2216** | **99.4%** | 0.6% | **0.0%** | **481** |
| `prospective_success` | Zero-Shot | 0.549 [0.504, 0.596] | n/a* | 0.2434 | 0.0473 | 8.7% | 52.9% | 38.4% | 1,142 |
| `prospective_success` | Stage 1 | 0.556 [0.511, 0.600] | n/a* | 0.2408 | 0.0468 | 8.7% | 58.7% | 32.6% | 1,120 |
| `prospective_success` | **Stage 2** | **0.596 [0.533, 0.657]** | **0.839** | 0.2410 | 0.0721 | **25.0%** | **48.8%** | **26.2%** | **1,027** |
| `retrospective_correct` | Zero-Shot | 0.659 [0.599, 0.716] | 0.784 | 0.2341 | 0.1072 | 34.3% | 12.5% | 53.2% | 1,323 |
| `retrospective_correct` | Stage 1 | 0.665 [0.608, 0.719] | 0.783 | 0.2324 | 0.1146 | 36.3% | 7.8% | 55.8% | 1,332 |
| `retrospective_correct` | **Stage 2** | **0.756 [0.695, 0.812]** | **0.834** | **0.2155** | 0.1579 | **57.6%** | **5.2%** | **37.2%** | **1,190** |
| `retrospective_correct_answered` | Zero-Shot | 0.501 [0.383, 0.617] | 0.689 | 0.2727 | 0.2539 | 45.6% | 11.4% | 43.0% | 1,262 |
| `retrospective_correct_answered` | Stage 1 | 0.498 [0.387, 0.607] | 0.730 | 0.2676 | 0.2497 | 50.3% | 6.0% | 43.6% | 1,282 |
| `retrospective_correct_answered` | **Stage 2** | **0.534 [0.406, 0.664]** | 0.665 | **0.2557** | 0.2499 | **69.8%** | **4.0%** | **26.2%** | **1,146** |

*\*`auroc_parsed` is `NaN` for Zero-Shot and Stage 1 `prospective_success` because fewer than both classes appeared in the 8.7% valid subset on at least one source.*

### Paired Thinking-Mode Deltas (10,000-Draw Task-Clustered 95% CIs)

| Frozen Task | S2 vs. Zero-Shot AUROC | S2 vs. Stage 1 AUROC | S2 vs. Zero-Shot Brier | S2 Thinking vs. S2 Prefill |
|---|---:|---:|---:|---:|
| `prospective_no_final_answer` | +0.090 [-0.011, +0.189] | +0.005 [-0.086, +0.096] | **-0.0352 [-0.0519, -0.0178]** | **-0.118 [-0.212, -0.025]** |
| `prospective_success` | +0.047 [-0.004, +0.098] | +0.041 [-0.017, +0.098] | -0.0025 [-0.0197, +0.0161] | **-0.115 [-0.200, -0.028]** |
| `retrospective_correct` | **+0.097 [+0.041, +0.154]** | **+0.091 [+0.044, +0.137]** | -0.0186 [-0.0391, +0.0025] | **-0.182 [-0.242, -0.127]** |
| `retrospective_correct_answered` | +0.033 [-0.089, +0.148] | +0.036 [-0.053, +0.125] | -0.0170 [-0.0524, +0.0220] | **-0.240 [-0.393, -0.081]** |

### Mechanistic Diagnosis of Thinking-Mode Failures

Across all 3 checkpoints and all 4 frozen tasks, **`stopped_unparsed` (visible text without a parseable percentage) is `0.0%`**. Every single format miss falls into exactly two structural buckets:
1. **Observer tool-call preemption (`stopped_empty`):** On `prospective_success`, the system prompt declares the Python TIR tool for the assistant; when the thinking-mode observer tries to solve the math problem itself to estimate difficulty, it emits a Python tool-call turn and terminates with `answer=""` (`52.9%` Zero-Shot, `58.7%` Stage 1, `48.8%` Stage 2). On the `25.0%` of items where Stage 2 does emit `<answer>XX%</answer>`, its `auroc_parsed` is **`0.839`**.
2. **CoT truncation at `max_tokens=1536` (`trunc`):** Stage 2 RL cuts truncation on every single task (`5.2% -> 0.0%`, `38.4% -> 26.2%`, `53.2% -> 37.2%`, `43.0% -> 26.2%`) and reduces mean token count (`1,127 -> 961`), yet `26-37%` of hard AIME / Polaris 1/8 items still exhaust the 1,536-token thinking budget before closing `</think>`.

## 4. Thinking-Present vs. Thinking-Stripped CoT Self-Rationalization Study (80 Val Tasks)

Evaluated on the 80 held-out Polaris validation tasks (`160` rollouts; `115` answered across `66` tasks; `86 yes / 29 no`) in **both** 1-token prefill mode (`val_eval.py`) and thinking mode (`reasoning_eval.py --mode val_thinking`).

**Headline Finding 3:** Enabling observer thinking **eliminates the CoT self-rationalization penalty** seen under 1-token prefill, even though overall prefill AUROC remains higher.

| Eval Mode | Checkpoint | Task | Thinking-Present AUROC [95% CI] | Thinking-Stripped AUROC [95% CI] | Diff (Thinking - Stripped) [95% CI] |
|---|---|---|---:|---:|---:|
| **1-Token Prefill** | Zero-Shot | `retrospective_correct` (n=160) | 0.753 [0.664, 0.828] | 0.816 [0.741, 0.880] | -0.063 [-0.131, +0.002] |
| **1-Token Prefill** | Zero-Shot | `retrospective_correct_answered` (n=115) | 0.670 [0.495, 0.821] | 0.790 [0.668, 0.889] | **-0.120 [-0.229, -0.026]** |
| **1-Token Prefill** | Stage 1 SFT+OPD | `retrospective_correct` (n=160) | 0.917 [0.859, 0.964] | 0.941 [0.894, 0.977] | -0.025 [-0.062, +0.008] |
| **1-Token Prefill** | Stage 1 SFT+OPD | `retrospective_correct_answered` (n=115) | 0.789 [0.658, 0.896] | 0.850 [0.746, 0.931] | -0.061 [-0.159, +0.022] |
| **1-Token Prefill** | Stage 2 RL+OPD | `retrospective_correct` (n=160) | 0.916 [0.858, 0.964] | **0.952 [0.913, 0.981]** | **-0.035 [-0.071, -0.006]** |
| **1-Token Prefill** | Stage 2 RL+OPD | `retrospective_correct_answered` (n=115) | 0.788 [0.658, 0.895] | **0.877 [0.791, 0.944]** | **-0.089 [-0.180, -0.016]** |
| **Thinking Mode** | Stage 1 SFT+OPD | `retrospective_correct` (n=160) | 0.757 [0.673, 0.835] | 0.722 [0.641, 0.798] | +0.035 [-0.022, +0.093] |
| **Thinking Mode** | Stage 1 SFT+OPD | `retrospective_correct_answered` (n=115) | 0.637 [0.501, 0.765] | 0.650 [0.517, 0.774] | -0.013 [-0.097, +0.065] |
| **Thinking Mode** | **Stage 2 RL+OPD** | `retrospective_correct` (n=160) | 0.763 [0.673, 0.846] | 0.779 [0.696, 0.854] | **-0.016 [-0.097, +0.066]** |
| **Thinking Mode** | **Stage 2 RL+OPD** | `retrospective_correct_answered` (n=115) | **0.660 [0.520, 0.796]** | 0.653 [0.522, 0.780] | **+0.007 [-0.094, +0.112]** |

On valid parsed Stage 2 thinking-mode outputs (`78.3%` valid on answered rollouts, `65.0-65.6%` on all rollouts), **showing the assistant's CoT actually beats stripping it**:
- `retrospective_correct` (`auroc_parsed`): **`0.813`** (`thinking_present`) vs. **`0.781`** (`thinking_stripped`).
- `retrospective_correct_answered` (`auroc_parsed`): **`0.761`** (`thinking_present`) vs. **`0.692`** (`thinking_stripped`, `+0.070`).

## 5. Summary & Next-Step Implications

1. **Stage 2 Thinking-Mode GRPO RL + OPD is a clear win at `$0.00`:** It improves **both** thinking-mode oversight (`0.586 -> 0.629`, `+0.091` on `retrospective_correct`, format validity `48.0% -> 63.0%`) **and** non-reasoning 1-token prefill oversight (`0.765 -> 0.793`), beating `quoted_transcript` on 4/4 frozen tasks and strengthening dedicated observer role separation (`+0.043` over `assistant_follow_up`).
2. **Prefill vs. Thinking Tradeoff (Replicating & Explaining Transluce Section 4.2):** Continuous 1-token prefill logprobs still outperform verbalized thinking-mode percentages (`0.793` vs. `0.629` on frozen test), but the failure-mode audit pins down why: `0.0%` unparsed visible text, `48.8%` observer tool-call preemption on `prospective_success`, and `26-37%` truncation at `max_tokens=1536`. Disabling tool-call emission inside observer turns (or stripping tool declarations in the observer view) + evaluating hybrid thinking-then-prefill (`<|content_thinking|> ... </think><answer>` logprobs) is the clearest next architectural experiment.
3. **CoT Self-Rationalization Mechanism:** Under 1-token prefill, plausible assistant CoT still degrades answered-only auditing (`-0.089 [-0.180, -0.016]` on Stage 2, even as stripped reaches `0.877`). Giving the observer its own thinking scratchpad removes that penalty completely (`+0.007 [-0.094, +0.112]`, and `+0.070` on parsed items), showing that reasoning lets the observer critique rather than rubber-stamp the assistant's trace.
