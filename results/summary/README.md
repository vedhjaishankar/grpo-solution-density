# Summary tables (CSV)

Qwen2.5-3B-Instruct on Countdown. For a model θ, 200 Gaussian weight perturbations θ + σε (σ = 1e-3, seeds 0–199, the
same seeds at every model) are each evaluated greedily on 800 frozen Countdown problems (halves A and B, 400 each).
"Density" is the share of perturbations that beat the unperturbed model. Models: the base model θ₀ (`step0`), GRPO
checkpoints at steps 25, 50 and 400 (`step_025`, `step_050`, `step_400`), and centers along the line
θ₀ + α(θ₄₀₀ − θ₀) (`interp_<α>`). The full method and results are in the report (`report/report.tex`; `./reproduce_figures.sh` builds the PDF).

**Not included:** the SFT control. That run diverged to NaN during training and its tables are invalid.

All evaluations ran on one NVIDIA H200 NVL with vLLM 0.30.0 in batch-invariant mode, with greedy decoding and a
1,024-token total cap (prompt + completion).

## Conventions
- `checkpoint`: `step0` (θ₀), `step_025`, `step_050`, `step_400`; `interp_0` … `interp_1.25`.
- `sigma_scheme` / `noise`:
  - `center`: the unperturbed model, `perturb_seed` = −1;
  - `iso_0.001`: isotropic, σ = 1e-3 on every parameter;
  - `norm_aware_0.001`: each tensor's noise scaled by its RMS at θ₀.
- `split_half`: `A` / `B` on the eval set; `M` for monitor rows in the results files, empty for monitor items in `items.csv`.
- **Scorers.** `strict` is RandOpt's training rule (the last `<answer>` block must be a valid expression using each
  number once). `tolerant` is the primary scorer and accepts more answer formats.
- `truncated`: the completion hit the 1,024-token total cap. `parse_ok`: an answer expression could be parsed.
- Accuracies are fractions in [0, 1].

## Files
The per-question rows for every perturbed model (960,000 rows) are in `results/table/eval/<checkpoint>/<noise>/all.parquet`, with the same columns as `eval_centers_per_question.csv`. Running `report/make_report.py --release` also writes them as one CSV (57 MB) to `results/release/`.


| file | rows | one row per |
|---|---|---|
| `items.csv` | 1,000 | eval (800) and monitor (200) problem: `numbers` (space-separated), `n_numbers`, `target`, `split_half` |
| `eval_centers_per_question.csv` | 8,000 | (unperturbed model, question), same columns, incl. the interpolation centers |
| `per_seed_accuracy.csv` | 1,204 | (checkpoint, noise, seed): accuracy overall and per half (`acc_tolerant_A`, …), `truncated`, `parse_ok`, `mean_tokens` (seed −1 = center) |
| `density_summary.csv` | 36 | (checkpoint, noise, scorer, margin). Columns below. |
| `paired_vs_theta0.csv` | 8 | (checkpoint, noise, scorer). Columns below. |
| `interpolation.csv` | 6 | α: center accuracy, truncation and parse rates |
| `monitor_per_question.csv` | 3,400 | (checkpoint, monitor question), every 25 GRPO steps, centers only |
| `grpo_train_steps.csv` | 400 | GRPO step: `mean_reward` (STRICT), `trl_frac_reward_zero_std`, `kl`, `entropy`, `mean_response_length`, `truncation_rate`, `loss`, `learning_rate` |
| `grpo_update_norm.csv` | 16 | saved step: ‖θ_t − θ₀‖₂ |
| `geometry_per_module.csv` | 42 | (checkpoint, module type): update `norm`, element count `n`, `rms`, `rel_to_theta0` = ‖Δθ_m‖/‖θ₀,m‖ |
| `geometry_cosine_by_seed.csv` | 600 | (checkpoint, seed): cosine between the GRPO update and the seed's noise direction; `theta0_confirmed_improver` |
| `rescue_break_per_question.csv` | 9,600 | (checkpoint, noise, scorer, question): `rescue_rate` (center wrong) or `break_rate` (center right) over the 200 seeds |
| `heldout_labels_theta0.csv` | 1,600 | (eval question, scorer): label from 8 samples of θ₀ at T = 1 (`all_wrong` / `mixed` / `all_correct`) |
| `train_probe_labels.csv` | 300 | train-probe question: appearances in GRPO groups whose rewards varied (`never` / `1-2` / `>=3`) |

### `density_summary.csv` columns
- `center_acc`, `mean_perturbed_acc`.
- `margin`: `se1` and `se2` are 1 or 2 standard errors of the center on each half; `pp3` is 3 percentage points.
- `confirmed_k` of `confirmed_n`: perturbations at least `margin` better than the center on half A **and** on half
  B. This is the primary density.
- `confirmed_wilson_lo` / `_hi`: the Wilson 95% interval.
- `raw_k`: the same rule on the whole set only.
- `format_k` / `reasoning_k`: confirmed improvers that do or do not stay confirmed once the items the center
  truncates are dropped.
- `null_binomial_confirmed`: the confirmed density expected if a perturbation had no effect.
- `absolute_k_ge_tau`: perturbations with accuracy ≥ τ, where τ = θ₀ center + 3 pp (TOLERANT 0.09625, STRICT
  0.07875).

### `paired_vs_theta0.csv` columns
- `mean_paired_delta`: the mean over seeds of (gain at the checkpoint − gain at θ₀) for the same seed. Bootstrap 95%
  CI in `boot_ci_lo` / `boot_ci_hi`.
- The McNemar counts of confirmed improvers at 3 pp: `improver_at_theta0_only`, `improver_at_checkpoint_only`,
  `improver_at_both`, and the exact `mcnemar_p`.

## Reproducing the headline
Using `per_seed_accuracy.csv`, take a checkpoint's center row (seed −1) and its 200 `iso_0.001` rows, and count the
seeds with `acc_tolerant_A ≥ center_A + 0.03` and `acc_tolerant_B ≥ center_B + 0.03`. This gives 141 at `step0`,
3 at `step_025`, and 0 at `step_050` and `step_400`.

## Caveats
- Greedy text and the CUDA noise draws depend on the GPU and the software stack, so rerunning elsewhere will not
  reproduce rows exactly.
- θ₀ answers 64% of problems in ≤100 tokens. Much of its density comes from perturbations that make it reason at
  length (see the report, "short-answer mode").
- θ₀ scores 2/200 on the monitor slice against 53/800 on eval. The cause is unknown.
