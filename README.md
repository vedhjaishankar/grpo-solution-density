# Does GRPO change the local solution density around a model's weights?

CSCE 642 (Deep Reinforcement Learning) final project, Texas A&M University.
Vedh Jaishankar and Tyler Lowry.

**Solution density** is the share of small random weight perturbations θ + σε that beat the unperturbed model θ.
We measure it for Qwen2.5-3B-Instruct on the Countdown arithmetic task:
- 200 fixed Gaussian perturbations at σ = 10⁻³;
- 800 held-out problems, split into two halves;
- an improver must gain at least 3 points on both halves.

We measure at the base model θ₀ and at GRPO checkpoints, reusing the same 200 perturbations everywhere.

| model | eval accuracy | improvers (out of 200) |
|---|---|---|
| θ₀ (base) | 6.6% | **141** |
| GRPO step 25 | 35.3% | **3** |
| GRPO step 50 | 48.4% | **0** |
| GRPO step 400 (final) | 71.8% | **0** |

`./reproduce_figures.sh` redraws every figure of the analysis from the included results.

- **SFT control:** it diverged to NaN during training. Its results are invalid and are not included.
- **Short-answer mode:** a post-hoc analysis suggests that much of θ₀'s density comes from perturbations that stop
  the base model from answering without reasoning (`figures/short_mode.png`).
  - θ₀ answers 64% of problems in 100 tokens or fewer.
  - Across perturbations, accuracy correlates −0.86 with the share of such short answers.

## Executables

This is a Python project, so there is no compiled binary. The two executables are shell scripts at the repository
root:

| script | what it does | needs | time |
|---|---|---|---|
| `./reproduce_figures.sh` | Recomputes the density analysis from the included per-question results and draws all 16 figures as PNGs in `figures/` | any machine with Python 3.11; CPU only | under a minute |
| `./run_pipeline.sh` | Runs the whole experiment from scratch: model download, density at θ₀, 400 GRPO steps, densities at the checkpoints, norm-aware noise, the SFT control, interpolation, reports | Linux and one large NVIDIA GPU (see below) | about 25–30 GPU-hours |

### Hardware note

All GPU results here were produced on a **Texas A&M CSCE lab GPU server with an NVIDIA H200 NVL (141 GB)**:
- one GPU per job;
- CUDA 13 toolkit, vLLM 0.30.0, PyTorch 2.13.0;
- an H100 NVL (94 GB) was used only for the early correctness checks.

On weaker machines, `run_pipeline.sh` will take much longer or may not work at all:
- vLLM needs a Linux machine with a recent NVIDIA GPU that supports bf16.
- GRPO keeps fp32 master weights of a 3B-parameter model on the same GPU as the vLLM rollout engine. We only ran it
  on the 141 GB card, and smaller cards may run out of memory.
- The full run writes about 300 GB of checkpoints.
- Greedy decoding and the CUDA noise draws are reproducible only on the same GPU model and software stack. On
  different hardware, numbers will differ slightly from the published ones.

`reproduce_figures.sh` has none of these requirements.

## Quick start (CPU, reproduces the analysis)

```bash
git clone https://github.com/vedhjaishankar/grpo-solution-density.git
cd grpo-solution-density
./reproduce_figures.sh
```

The script creates `.venv-analysis` (numpy, pandas, scipy, matplotlib; it uses `uv` if installed, else `pip`).
It then:
- rewrites `results/reports/density.json` from the tables in `results/table/`. The result is identical to the
  published run's.
- draws every figure into `figures/`, for example `density_bars.png` (the main result), `perturbed_accuracy.png`,
  `paired_seeds.png`, `grpo_training.png`, `interpolation.png` and `short_mode.png`.

## Running the full experiment (GPU)

**1. GPU environment.** Linux and Python 3.11, with [`uv`](https://docs.astral.sh/uv/):
```bash
uv venv .venv-gpu --python 3.11
uv pip sync --python .venv-gpu requirements-gpu.lock.txt
```
The lock file pins vllm 0.30.0, torch 2.13.0, transformers 5.18.0, trl 1.17.1 and the CUDA 13.0 compiler packages.
`run_pipeline.sh` points `CUDA_HOME` at the venv's own CUDA 13 toolkit and refuses to start unless `nvcc` reports
13.0.

**2. Start from a clean state.** The repository ships the published run's frozen outputs, and the pipeline refuses
to overwrite them:
```bash
mkdir -p published && mv configs/tau.yaml configs/checkpoints.yaml results/table results/reports published/
```

**3. Run**, all stages or a subset in order:
```bash
CUDA_VISIBLE_DEVICES=0 ./run_pipeline.sh                    # everything
CUDA_VISIBLE_DEVICES=0 ./run_pipeline.sh fetch theta0       # only some stages
```

| stage | what it runs | approx. time on one H200 |
|---|---|---|
| `fetch` | downloads Qwen2.5-3B-Instruct at the pinned revision; checks every file's sha256 | minutes |
| `theta0` | density at θ₀ (200 seeds × 800 problems); freezes τ; 8 samples per problem for the collapse labels | ~1.5 h |
| `grpo` | 400 GRPO steps (TRL, colocated vLLM); monitor accuracy per checkpoint; chooses early, middle and final | ~15 h |
| `ckpts` | density and update geometry at the three chosen checkpoints | ~4 h |
| `normaware` | density with per-tensor norm-aware noise at θ₀ and at the final checkpoint | ~2.5 h |
| `sft` | SFT control: data from the final model's correct samples, 3 epochs, matched epoch, its density | ~2.5 h |
| `interp` | accuracy along θ₀ + α(θ_final − θ₀) for 6 values of α | ~15 min |
| `reports` | CPU analyses from the tables | minutes |

Evaluation jobs resume where they stopped when rerun; a killed GRPO run restarts from step 0. Large files go to
`work/` (override with `--set servers.local.ckpt_dir=/big/disk/ckpts`, and the same for `model_dir`). Logs go to
`logs/`. Afterwards, `./reproduce_figures.sh` redraws the figures from the new tables.

## Repository layout

```
configs/base.yaml          every number the code uses (override any key with --set a.b=value)
configs/tau.yaml           frozen after θ₀ (absolute-density threshold)    } outputs of the published run
configs/checkpoints.yaml   frozen after GRPO (chosen checkpoints)          }
daa/                       the library: data, splits, prompt, scoring, perturbation, evaluation, density,
                           geometry, collapse labels, GRPO and SFT training
scripts/                   one entry point per job (run_pipeline.sh calls them)
data/                      Countdown data (checksummed) and the frozen eval/monitor/pool splits
results/table/             per-question results of every evaluation (parquet; 968,000 eval rows)
results/summary/           the same results as small CSVs, with a column dictionary (README.md)
results/geometry/          update geometry per checkpoint; results/grpo_logs/: GRPO training logs
analysis/make_figures.py   draws every figure from the results (run by reproduce_figures.sh); output in figures/
tests/                     CPU tests (pytest); GPU tests run with --gpu
```

## Tests

```bash
uv venv .venv --python 3.11
uv pip install --python .venv -r requirements-cpu.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest tests/                     # CPU, about 2 minutes
.venv-gpu/bin/python -m pytest --gpu tests/test_gpu.py  # on a GPU machine: vLLM noise equals transformers' bit for bit
```

## Method details that matter

- **Pinned model.** θ₀ is loaded only at the pinned Hugging Face revision, with a sha256 for every file.
- **Perturbations.**
  - The noise for each tensor is keyed on `blake2b(namespace | seed | parameter name)`.
  - It is added in fp32. The model is restored by copying a pristine snapshot, never by subtracting the noise.
  - vLLM's fused attention and MLP tensors get the concatenation of their pieces' noise, so one seed is the same
    perturbation in transformers, in vLLM and in the geometry code.
- **Evaluation.**
  - Greedy decoding with vLLM batch-invariant mode on.
  - One fixed generate call per evaluation.
  - A cap of 1,024 tokens in total (prompt plus completion).
- **Scorers.** STRICT is the GRPO reward rule and TOLERANT (primary) accepts more answer formats. Density is
  reported under both.
- **Splits.** Eval (800), monitor (200) and training pool (10,000) are disjoint by canonical problem. The eval set
  is used only for density, and the monitor set only for training curves and checkpoint choice.

`PROVENANCE.md` lists the code adapted from the authors' earlier project and the data sources.
