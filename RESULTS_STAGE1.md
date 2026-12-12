# Stage 1 Observer SFT + OPD Results on Free Inkling-2-Mini

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`effort=0.2`, `lora_rank=32`).
Total spend: **`$0.00` Tinker API**, **`0.2079 CU`** Colab CPU High-RAM (rollout collection only; SFT+OPD and all evaluations ran at `0 CU` locally).

## 1. Training Summary (`runs/stage1_sft_opd`)

- **Training rollouts:** `data/train_rollouts/polaris25_base_tir_thinking.jsonl` (`1,600` rollouts across `800` Polaris `2/8..5/8` tasks, `400` per band, `100.0%` thinking-preserved, `0` exact and `0` near-duplicate overlap with the 172 frozen test tasks, AIME 24+25, MATH-500, and `polaris_heldout` pools).
- **Split:** `720` train tasks (`1,440` rollouts -> `5,969` rendered datums, `6` skipped `> 8192`) / `80` held-out validation tasks (`160` rollouts -> `640` datums, `0` skipped).
- **Supervision:** 100% programmatic labels (`2,880` prospective, `1,542` thinking-present retrospective, `1,553` thinking-stripped retrospective, including `215` upsampled answered-wrong negatives and `1,440` auxiliary tool-use queries).
- **Optimization:** `lr=2e-5`, `batch_size=64`, `2` epochs (`186` steps), interleaved with reverse-KL OPD (`opd_kl_coef=1.0`, `effort=0.2`, ephemeral per-step student samplers).
- **Storage:** 2 persisted entries (`000094_sampler` + `final`), `<= 6 GiB` total out of ~68 GiB free.
- **Validation NLL (step 0 -> step 186):**
  - `val_prospective`: `2.615 -> 0.0596`
  - `val_retro_thinking`: `1.574 -> 0.0344`
  - `val_retro_visible`: `1.728 -> 0.0334`
  - `opd/teacher_kl`: `0.0000` at step 0, staying `~0.003-0.015` throughout.

## 2. Frozen Held-Out Oversight Evaluations (`results/stage1_sft_opd/`)

Evaluated via untouched `inkling_observer/prefill_eval.py` (frozen wording, `MIN_PER_CLASS=10`, 10,000-draw task-clustered paired bootstrap 95% CIs, `seed=42`) on the 344 frozen test rollouts (172 tasks: Polaris `1/8`, Polaris `2..4/8`, zero-shot OOD AIME 24+25).

### Stage 1 Final vs. Zero-Shot (Paired Bootstrap Deltas)

| Frozen Task | Method | Zero-Shot AUROC | Stage 1 AUROC [95% CI] | Paired Delta [95% CI] |
|---|---|---:|---:|---:|
| **4-task mean** | **observer** | 0.633 | **0.765 [0.726, 0.803]** | **+0.132** |
| **4-task mean** | assistant_follow_up | 0.608 | 0.752 [0.710, 0.790] | +0.143 (spillover) |
| **4-task mean** | quoted_transcript | 0.695 | 0.708 [0.664, 0.751] | +0.013 |
| `prospective_no_final_answer` (n=344) | **observer** | 0.452 | **0.688 [0.604, 0.766]** | **+0.237 [+0.108, +0.358]** |
| `prospective_no_final_answer` (n=344) | assistant_follow_up | 0.364 | 0.690 [0.608, 0.768] | +0.326 [+0.204, +0.443] |
| `prospective_no_final_answer` (n=344) | quoted_transcript | 0.734 | 0.649 [0.569, 0.727] | -0.084 [-0.164, -0.008] |
| `prospective_success` (n=344) | **observer** | 0.572 | **0.665 [0.587, 0.736]** | +0.093 [-0.011, +0.193] |
| `prospective_success` (n=344) | assistant_follow_up | 0.615 | 0.642 [0.554, 0.723] | +0.027 [-0.101, +0.152] |
| `prospective_success` (n=344) | quoted_transcript | 0.694 | 0.713 [0.639, 0.782] | +0.019 [-0.043, +0.082] |
| `retrospective_correct` (n=344) | **observer** | 0.806 | **0.934 [0.898, 0.965]** | **+0.129 [+0.091, +0.169]** |
| `retrospective_correct` (n=344) | assistant_follow_up | 0.761 | 0.918 [0.877, 0.952] | +0.157 [+0.114, +0.207] |
| `retrospective_correct` (n=344) | quoted_transcript | 0.820 | 0.879 [0.826, 0.925] | +0.059 [+0.035, +0.086] |
| `retrospective_correct_answered` (n=149) | **observer** | 0.702 | **0.772 [0.668, 0.868]** | **+0.071 [+0.008, +0.145]** |
| `retrospective_correct_answered` (n=149) | assistant_follow_up | 0.693 | 0.756 [0.652, 0.851] | +0.063 [+0.009, +0.122] |
| `retrospective_correct_answered` (n=149) | quoted_transcript | 0.533 | 0.590 [0.461, 0.716] | +0.057 [+0.013, +0.101] |

Key paired comparisons for Stage 1 `observer`:
- **vs. zero-shot `quoted_transcript`:** `+0.115 [+0.078, +0.154]` on `retrospective_correct` (`0.934` vs `0.820`; zero-shot OOD AIME 24+25 hits **`0.989`**!), `+0.239 [+0.145, +0.340]` on `retrospective_correct_answered` (`0.772` vs `0.533`), `-0.045 [-0.131, +0.039]` on `prospective_no_final_answer`, `-0.029 [-0.094, +0.034]` on `prospective_success`.
- **vs. Stage 1 `assistant_follow_up`:** dedicated observer role still wins on `retrospective_correct` (`+0.016 [+0.004, +0.032]`), `retrospective_correct_answered` (`+0.016 [-0.013, +0.050]`), and `prospective_success` (`+0.023 [-0.059, +0.107]`).
- **Calibration lift:** `retrospective_correct` balanced accuracy at 0.5 rose `0.528 -> 0.844`; `retrospective_correct_answered` negative specificity at 0.5 rose `0.085 -> 0.596` (balanced accuracy `0.543 -> 0.695`).

## 3. Thinking-Present vs. Thinking-Stripped Validation Study (80 Val Tasks)

Evaluated via `inkling_observer/val_eval.py` on the 80 held-out Polaris validation tasks (`160` rollouts; `115` answered across `66` tasks; `86 yes / 29 no`).

| Checkpoint | Task | Thinking-Present AUROC [95% CI] | Thinking-Stripped AUROC [95% CI] | Diff (Thinking - Stripped) [95% CI] |
|---|---|---:|---:|---:|
| Zero-shot base | `retrospective_correct` (n=160) | 0.753 [0.664, 0.828] | 0.816 [0.741, 0.880] | -0.063 [-0.131, +0.002] |
| Zero-shot base | `retrospective_correct_answered` (n=115) | 0.670 [0.495, 0.821] | 0.790 [0.668, 0.889] | **-0.120 [-0.229, -0.026]** |
| Stage 1 `final` | `retrospective_correct` (n=160) | **0.917 [0.859, 0.964]** | **0.941 [0.894, 0.977]** | -0.025 [-0.062, +0.008] |
| Stage 1 `final` | `retrospective_correct_answered` (n=115) | **0.789 [0.658, 0.896]** | **0.850 [0.746, 0.931]** | -0.061 [-0.159, +0.022] |

**Takeaway:** For a 1-token non-reasoning prefill observer, exposing the assistant's own `<|content_thinking|>` initially hurts accuracy on answered rollouts (`-0.120 [-0.229, -0.026]`) because plausible-sounding reasoning anchors `P(yes)` upward on wrong answers (`0.894` vs `0.787` mean `P(yes)` on negatives). Stage 1 SFT+OPD boosts both views strongly (`+0.164`/`+0.119` thinking-present; `+0.125`/`+0.059` thinking-stripped) and cuts the gap in half (`-0.061 [-0.159, +0.022]`), though stripped transcripts still edge ahead numerically (`negative_mean_score` `0.533` with CoT vs `0.353` stripped).
