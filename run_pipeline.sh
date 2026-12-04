#!/usr/bin/env bash
# The full experiment on one GPU, in order. Needs Linux, one large NVIDIA GPU (developed and run on an
# NVIDIA H200 NVL, 141 GB), the GPU environment (.venv-gpu, see README) and about 300 GB of disk under work/.
# Takes roughly 25-30 GPU-hours end to end. See README "Running the full experiment".
#
#   CUDA_VISIBLE_DEVICES=0 ./run_pipeline.sh            # every stage
#   CUDA_VISIBLE_DEVICES=0 ./run_pipeline.sh grpo ckpts # only some stages, in the order given
#
# Stages: fetch theta0 grpo ckpts normaware sft interp reports
# Evaluation jobs resume where they stopped when rerun; a killed GRPO run restarts from step 0.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$PWD
S=local
PY=$REPO/.venv-gpu/bin/python
die() { echo "run_pipeline: $*" >&2; exit 1; }

[ -x "$PY" ] || die "no .venv-gpu; create it first (README, 'GPU environment')."
command -v nvidia-smi >/dev/null || die "no NVIDIA GPU visible (nvidia-smi not found)."

# CUDA 13 toolkit from the venv (flashinfer compiles kernels at first use), and every cache under work/cache.
export CUDA_HOME=$REPO/.venv-gpu/lib/python3.11/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$REPO/.venv-gpu/bin:$PATH
rel=$(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | awk '{print $2}' || true)
[ "$rel" = "13.0" ] || die "nvcc must be release 13.0 from the venv (got '${rel}')."
C=$REPO/work/cache
export XDG_CACHE_HOME=$C VLLM_CACHE_ROOT=$C/vllm FLASHINFER_WORKSPACE_BASE=$C TRITON_HOME=$C \
       TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor CUDA_CACHE_PATH=$C/nv PYTHONUNBUFFERED=1
mkdir -p "$C" logs

cfg() {   # a value from configs/base.yaml, e.g. cfg collapse.heldout.G (lists print space-separated)
  "$PY" -c 'import sys, yaml
d = yaml.safe_load(open("configs/base.yaml"))
for k in sys.argv[1].split("."): d = d[k]
print(" ".join(map(str, d)) if isinstance(d, list) else d)' "$1"
}
chosen() { "$PY" -c 'import sys, yaml; print(yaml.safe_load(open("configs/checkpoints.yaml"))[sys.argv[1]])' "$1"; }
run() { echo "== $*"; "$PY" "$@"; }

stage_fetch() {    # theta_0 at the pinned revision, every file checked by sha256
  run scripts/fetch_model.py
}
stage_theta0() {   # density at theta_0 (freezes configs/tau.yaml), sampled labels for the collapse analysis
  [ -e configs/tau.yaml ] && die "configs/tau.yaml exists (the published run's). Move it aside to start a fresh run."
  run scripts/eval_density.py --server $S --checkpoint step0 --eval-set eval --scheme iso
  run scripts/set_tau.py
  G=$(cfg collapse.heldout.G)
  run scripts/sample_eval.py --server $S --checkpoint step0 --eval-set eval --n-samples "$G" \
      --temperature "$(cfg collapse.heldout.temperature)" --top-p "$(cfg collapse.heldout.top_p)" --tag "collapse_G$G"
}
stage_grpo() {     # 400 GRPO steps (batch-invariant mode OFF), monitor curve, checkpoint choice
  [ -e configs/checkpoints.yaml ] && die "configs/checkpoints.yaml exists (the published run's). Move it aside first."
  ( unset VLLM_BATCH_INVARIANT; run scripts/train_grpo.py --server $S )
  run scripts/monitor_eval.py --server $S --family grpo
  run scripts/choose_checkpoints.py
}
stage_ckpts() {    # density and update geometry at the early, middle and final checkpoints
  for a in early middle final; do
    ck=$(chosen "$a")
    run scripts/eval_density.py --server $S --checkpoint "$ck" --eval-set eval --scheme iso
    run scripts/geometry_report.py --server $S --checkpoint "$ck"
  done
}
stage_normaware() {  # norm-aware noise at theta_0 and at the final checkpoint
  rms=results/checks/rms_step0.json
  [ -f "$rms" ] || run scripts/rms_table.py --out "$rms"
  for ck in step0 "$(chosen final)"; do
    run scripts/eval_density.py --server $S --checkpoint "$ck" --eval-set eval --scheme norm_aware --rms-table "$rms"
  done
}
stage_sft() {      # SFT control: data from theta_final's correct samples, 3 epochs, matched epoch, its density
  run scripts/sample_eval.py --server $S --checkpoint "$(chosen final)" --eval-set pool \
      --n-samples "$(cfg sft.samples_per_item)" --temperature "$(cfg sft.temperature)" --top-p "$(cfg sft.top_p)" \
      --tag sft_data
  run scripts/sft.py data --server $S
  ( unset VLLM_BATCH_INVARIANT; run scripts/sft.py train --server $S )
  run scripts/monitor_eval.py --server $S --family sft
  run scripts/sft.py pick --server $S
  run scripts/eval_density.py --server $S --checkpoint sft_matched --eval-set eval --scheme iso
  run scripts/geometry_report.py --server $S --checkpoint sft_matched
}
stage_interp() {   # centers along theta_0 + alpha * (theta_final - theta_0)
  run scripts/make_interpolation.py --server $S
  for a in $(cfg geometry.interpolation_alphas); do
    lab=interp_$("$PY" -c 'import sys; print(f"{float(sys.argv[1]):g}")' "$a")
    run scripts/eval_density.py --server $S --checkpoint "$lab" --eval-set eval --center-only
  done
}
stage_reports() {  # CPU analyses from the tables
  run scripts/density_report.py
  run scripts/collapse_report.py --server $S
}

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(fetch theta0 grpo ckpts normaware sft interp reports)
for st in "${STAGES[@]}"; do
  declare -F "stage_$st" >/dev/null || die "unknown stage '$st' (fetch theta0 grpo ckpts normaware sft interp reports)"
done
for st in "${STAGES[@]}"; do
  echo "######## stage: $st  ($(date '+%F %T'))"
  "stage_$st" 2>&1 | tee -a "logs/pipeline_$st.log"
done
echo "Done. Rebuild the report from the new tables with ./reproduce_figures.sh"
