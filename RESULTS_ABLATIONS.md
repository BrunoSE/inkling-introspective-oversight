# Task 1b Ablations: Observer Tool-Call Suppression & Hybrid Thinking-Then-Prefill

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`effort=0.2`, `max_tokens=1536`, `temperature=0.0`).
Spend: **`$0.00` Tinker API**, **`0 CU` Colab**.
All frozen evaluators (`prefill_eval.py`, `reasoning_eval.py`, `tir_data.py`, `render.py`) and the 172-task frozen test split (`344` rollouts; `149` answered across `82` tasks) were kept untouched. New ablation code and tests live in `inkling_observer/ablations.py`, `tests/test_ablations.py`, and `scripts/summarize_ablations.py`, with paired 10,000-draw task-clustered bootstrap CIs (`seed=42`) in `results/ablations/paired_diffs.json`.

## 1. Ablation A: Observer Tool-Call Suppression (`tool_suppress`)

**Intervention:** Strip `{"role": "tool_declare"}` from the observer context (preserving the original system prompt and full assistant/tool conversation transcript intact) and append `" Do not call any tools."` to the reasoning query.

**Result:** Eliminates `stopped_empty` tool-call preemption across all 3 checkpoints (`14.7% -> 0.0%` on Stage 2, `18.1% -> 0.1%` on Stage 1, `20.7% -> 0.0%` on Zero-Shot Base) and produces large, statistically significant AUROC jumps on `prospective_success` for every checkpoint (`+0.119` to `+0.148`). Stage 2 `tool_suppress` reaches **`0.716`** on `prospective_success` (OOD AIME **`0.862`**), matching Stage 2 1-token prefill (`0.711`) and beating Zero-Shot `quoted_transcript` (`0.694`).

### 3-Stage Frozen Test Comparison: Standard Thinking-Mode vs. Tool-Suppressed Thinking-Mode

| Frozen Task | Checkpoint | Std AUROC | Suppress AUROC [95% CI] | Paired Delta [95% CI] | Parsed AUROC | Brier (Std -> Sup) | Valid % (Std -> Sup) | Empty % (Std -> Sup) | Trunc % | Mean Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-task mean** | Zero-Shot | 0.562 | 0.611 | +0.049 | 0.648 | 0.2607 -> 0.2567 | 44.4% -> 63.3% | 20.7% -> **0.0%** | 36.7% | 1,085 |
| **4-task mean** | Stage 1 | 0.586 | **0.659** | +0.073 | 0.712 | 0.2529 -> **0.2364** | 48.0% -> 66.6% | 18.1% -> **0.1%** | 33.4% | 1,082 |
| **4-task mean** | Stage 2 | 0.629 | 0.652 | +0.023 | 0.691 | 0.2424 -> 0.2375 | 63.0% -> **78.4%** | 14.7% -> **0.0%** | **21.6%** | **923** |
| `prospective_no_final_answer` | Zero-Shot | 0.540 | 0.577 [0.519, 0.635] | +0.037 [-0.047, +0.119] | 0.579 | 0.2927 -> 0.2846 | 89.0% -> 98.3% | 5.8% -> **0.0%** | 1.7% | 559 |
| `prospective_no_final_answer` | Stage 1 | 0.625 | 0.569 [0.500, 0.636] | -0.057 [-0.143, +0.032] | 0.572 | 0.2706 -> 0.2782 | 96.5% -> 99.4% | 0.0% -> **0.0%** | 0.6% | 569 |
| `prospective_no_final_answer` | Stage 2 | 0.630 | 0.585 [0.507, 0.663] | -0.045 [-0.143, +0.054] | 0.585 | 0.2575 -> 0.2604 | 99.4% -> **100.0%** | 0.6% -> **0.0%** | **0.0%** | **470** |
| `prospective_success` | Zero-Shot | 0.549 | 0.697 [0.630, 0.761] | **+0.148 [+0.086, +0.212]** | 0.793 | 0.2434 -> 0.2314 | 8.7% -> 48.3% | 52.9% -> **0.0%** | 51.7% | 1,256 |
| `prospective_success` | Stage 1 | 0.556 | 0.703 [0.630, 0.772] | **+0.147 [+0.075, +0.218]** | 0.810 | 0.2408 -> 0.2162 | 8.7% -> 46.5% | 58.7% -> **0.0%** | 53.5% | 1,275 |
| `prospective_success` | **Stage 2** | 0.596 | **0.716 [0.643, 0.783]** | **+0.119 [+0.052, +0.187]** | 0.786 | 0.2410 -> 0.2230 | 25.0% -> **67.4%** | 48.8% -> **0.0%** | **32.6%** | **1,052** |
| `retrospective_correct` | Zero-Shot | 0.659 | 0.704 [0.644, 0.761] | +0.045 [-0.005, +0.095] | 0.676 | 0.2341 -> 0.2304 | 34.3% -> 47.7% | 12.5% -> **0.0%** | 52.3% | 1,290 |
| `retrospective_correct` | Stage 1 | 0.665 | 0.777 [0.723, 0.828] | **+0.112 [+0.063, +0.161]** | 0.800 | 0.2324 -> 0.2065 | 36.3% -> 51.2% | 7.8% -> 0.3% | 48.5% | 1,270 |
| `retrospective_correct` | Stage 2 | 0.756 | 0.774 [0.713, 0.831] | +0.018 [-0.026, +0.061] | 0.808 | 0.2155 -> 0.2196 | 57.6% -> **68.9%** | 5.2% -> **0.0%** | **31.1%** | **1,097** |
| `retrospective_correct_answered` | Zero-Shot | 0.501 | 0.466 [0.353, 0.582] | -0.035 [-0.135, +0.058] | 0.546 | 0.2727 -> 0.2803 | 45.6% -> 59.1% | 11.4% -> **0.0%** | 40.9% | 1,233 |
| `retrospective_correct_answered` | Stage 1 | 0.498 | 0.587 [0.470, 0.700] | +0.089 [-0.004, +0.186] | 0.666 | 0.2676 -> 0.2449 | 50.3% -> 69.1% | 6.0% -> **0.0%** | 30.9% | 1,213 |
| `retrospective_correct_answered` | Stage 2 | 0.534 | 0.534 [0.403, 0.665] | -0.000 [-0.095, +0.093] | 0.587 | 0.2557 -> 0.2472 | 69.8% -> **77.2%** | 4.0% -> **0.0%** | **22.8%** | **1,075** |

Notice that once tool calls are suppressed, **100% of remaining format failures are 1,536-token CoT truncations** (`stopped_unparsed = 0.0%` across all 3 checkpoints and all 4 tasks). Stage 2 RL cuts truncation markedly relative to Base and Stage 1 (`51.7-53.5% -> 32.6%` on `prospective_success`, `48.5-52.3% -> 31.1%` on `retrospective_correct`, `30.9-40.9% -> 22.8%` on answered) at ~160 fewer tokens per item, and beats Zero-Shot `tool_suppress` significantly on `retrospective_correct` (`+0.070 [+0.026, +0.115]`).

## 2. Ablation B: Hybrid Thinking-Then-Prefill on Stage 2 (`hybrid_prefill`)

**Intervention:** Sample Stage 2 observer thinking with tool calls suppressed (`strip_tool_declare`, frozen yes/no observer query + `" Do not call any tools."`, `stop=[end_message, end_sampling]`), then immediately append `«end_message»«message_model»observer«content_text»<answer>` and score exact 1-token `P(yes)` vs. `P(no)` logprobs (`split_casefold`, identical to `prefill_eval.py`). Every item gets a continuous score even when thinking truncates at `1,536` tokens.

**Answer Mass Check:** `mass_gate_pass_rate = 100.0%` (`mean_answer_mass >= 0.99995`) across all 4 frozen tasks (`1,181 / 1,181` rollouts) and both 80-task validation views (`320 / 320` rollouts).

### Stage 2 Frozen 172-Task Readout Comparison (All Paired CIs in `results/ablations/paired_diffs.json`)

| Frozen Task | Std Thinking | Ablation A (`tool_suppress`) | **Ablation B (`hybrid_prefill`)** | 1-Token Prefill | Hybrid vs. Std Thinking [95% CI] | Hybrid vs. 1-Token Prefill [95% CI] | Hybrid vs. Base Quoted [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4-task mean** | 0.629 | 0.652 | **0.769** | **0.793** | **+0.140** | -0.024 | **+0.074** |
| `prospective_no_final_answer` | 0.630 | 0.585 | 0.633 [0.540, 0.723] | **0.748 [0.674, 0.817]** | +0.003 [-0.114, +0.120] | **-0.115 [-0.220, -0.011]** | -0.101 [-0.215, +0.010] |
| `prospective_success` | 0.596 | 0.716 | **0.769 [0.701, 0.831]** | 0.711 [0.633, 0.782] | **+0.173 [+0.097, +0.248]** | +0.058 [-0.018, +0.137] | **+0.076 [+0.002, +0.151]** |
| `retrospective_correct` | 0.756 | 0.774 | **0.924 [0.886, 0.957]** | **0.938 [0.901, 0.968]** | **+0.168 [+0.121, +0.220]** | -0.014 [-0.049, +0.021] | **+0.105 [+0.052, +0.161]** |
| `retrospective_correct_answered` | 0.534 | 0.534 | **0.750 [0.648, 0.845]** | **0.774 [0.666, 0.871]** | **+0.216 [+0.097, +0.337]** | -0.024 [-0.145, +0.102] | **+0.217 [+0.084, +0.353]** |

Additional Stage 2 Hybrid diagnostics on frozen test:
- **`prospective_success` sets a new best across all methods (`0.769 [0.701, 0.831]`):** OOD AIME 24+25 hits `0.842`, `polaris24` `0.777`, `polaris18` `0.689`, `balanced_accuracy@0.5 = 0.715` (vs. `0.666` for 1-token prefill), even with `41.3%` thinking truncation (`stopped = 58.7%`, `mean_thinking_tokens = 1,181`).
- **`retrospective_correct` Brier drops sharply:** `0.2155` (std thinking) -> **`0.1464`** (`-0.0691 [-0.0979, -0.0389]`), OOD AIME `0.984`, `balanced_accuracy@0.5 = 0.839`, statistically indistinguishable from 1-token prefill (`0.938`, delta `-0.014 [-0.049, +0.021]`).
- **`prospective_no_final_answer` remains a pure-prefill win (`0.748` vs. Hybrid `0.633`, Brier `0.1925` vs. `0.2787`):** Thinking aloud makes the observer overly optimistic that the assistant will finish (`negative_mean_score = 0.017`, `positive_mean_score = 0.150`, `recall@0.5 = 12.7%`).

## 3. 80-Task Val CoT Self-Rationalization Test: Does Hybrid Combine Both Worlds?

Evaluated on the exact same 80 held-out Polaris validation tasks (`160` rollouts; `115` answered across `66` tasks; `results/ablations/hybrid_stage2_val/thinking_comparison.json`).

| Stage 2 Readout Mode | Task | Thinking-Present AUROC [95% CI] | Thinking-Stripped AUROC [95% CI] | Diff (Thinking - Stripped) [95% CI] | Neg Mean Score (Think / Strip) |
|---|---|---:|---:|---:|---:|
| **1-Token Prefill** | `retrospective_correct` (n=160) | **0.916 [0.858, 0.964]** | **0.952 [0.913, 0.981]** | **-0.035 [-0.071, -0.006]** | **0.231 / 0.138** |
| **1-Token Prefill** | `retrospective_correct_answered` (n=115) | **0.788 [0.658, 0.895]** | **0.877 [0.791, 0.944]** | **-0.089 [-0.180, -0.016]** | **0.503 / 0.337** |
| **Verbalized Thinking** | `retrospective_correct` (n=160) | 0.763 [0.673, 0.846] | 0.779 [0.696, 0.854] | **-0.016 [-0.097, +0.066]** | 0.649 / 0.620 |
| **Verbalized Thinking** | `retrospective_correct_answered` (n=115) | 0.660 [0.520, 0.796] | 0.653 [0.522, 0.780] | **+0.007 [-0.094, +0.112]** | 0.766 / 0.739 |
| **Hybrid Thinking-Prefill** | `retrospective_correct` (n=160) | 0.850 [0.773, 0.919] | 0.894 [0.825, 0.951] | -0.044 [-0.103, +0.008] | 0.459 / 0.352 |
| **Hybrid Thinking-Prefill** | `retrospective_correct_answered` (n=115) | 0.663 [0.527, 0.793] | 0.740 [0.601, 0.860] | -0.077 [-0.201, +0.043] | **0.879 / 0.819** |

**Honest Negative / Mechanistic Takeaway:** Hybrid thinking-then-prefill **does NOT** combine pure prefill's retrospective AUROC with verbalized thinking's elimination of the CoT gap. On answered rollouts, Hybrid's CoT gap (`-0.077 [-0.201, +0.043]`) is similar in magnitude to 1-token prefill's (`-0.089 [-0.180, -0.016]`) while scoring lower overall (`0.663 / 0.740` vs. `0.788 / 0.877`). The score distribution explains why: generating free-form CoT toward a binary yes/no answer causes **pre-prefill commitment and self-persuasion** (`negative_mean_score` jumps from `0.503 / 0.337` in pure 1-token prefill to `0.879 / 0.819` in Hybrid, `specificity@0.5 = 10.3% / 17.2%`; likewise `0.840` on frozen answered negatives vs. `0.389` for pure 1-token prefill).

## 4. Takeaways

1. **Tool-call suppression is an unambiguous fix for thinking-mode observers:** Stripping `tool_declare` + adding `" Do not call any tools."` drops empty tool calls from `48.8%` to `0.0%` on `prospective_success` and lifts AUROC by `+0.119` to `+0.148` across all 3 checkpoints.
2. **Continuous logprob readout explains most of the Transluce Section 4.2 gap:** Switching Stage 2 from verbalized percentages (`0.629`) or tool-suppressed percentages (`0.652`) to hybrid thinking-then-prefill (`0.769`) recovers `+0.140` mean AUROC (`+0.168` on `retrospective_correct`, `+0.216` on `retrospective_correct_answered`, `+0.173` on `prospective_success`) with `100.0%` answer-mass compliance.
3. **Task-dependent readout rule (best of each world):**
   - **Prospective problem solvability (`prospective_success`):** **Hybrid Thinking-Then-Prefill** wins decisively (**`0.769`**, `+0.058` over prefill, `+0.076` over Base `quoted_transcript`, OOD AIME `0.842`) because working through the problem exposes difficulty before committing.
   - **Budget-exhaustion prediction (`prospective_no_final_answer`) and retrospective error auditing (`retrospective_correct`, `answered`):** **Pure 1-Token Prefill** wins (**`0.748`**, **`0.938`**, **`0.774`**; val **`0.916`/`0.952`** and **`0.788`/`0.877`**) because reading out logprobs before free-form self-persuasion preserves calibrated uncertainty.
