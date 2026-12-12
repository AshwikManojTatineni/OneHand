#!/bin/bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-type=END,FAIL
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One script for every mode; resources and the account come from run.sh. Source is bind-mounted read-write at
# /workspace/run, so results land in the repo (results/stereoradar/, checkpoints/learned/, logs/).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
MODE="${1:?mode}"; shift || true
SIF_CPU="$ONEHAND_SIF/onehand_cpu.sif"
SIF_MJX="$ONEHAND_SIF/onehand_mjx.sif"
SIF_ISAAC="$ONEHAND_SIF/isaac-lab_${ONEHAND_ISAACLAB_TAG}.sif"
need() { [ -f "$1" ] || { echo "Missing $1; run ./install.sh $2 first." >&2; exit 1; }; }
echo "== $MODE job ${SLURM_JOB_ID} array ${SLURM_ARRAY_TASK_ID:-none} restart ${SLURM_RESTART_COUNT:-0} on $(hostname)"
git rev-parse HEAD 2>/dev/null | sed 's/^/== git /' || true

BASE=(apptainer exec --containall --cleanenv
  -B "$PWD:/workspace/run:rw" -B "$ONEHAND_MENAGERIE:/workspace/run/assets/mujoco_menagerie:ro" --pwd /workspace/run)

gpu_log() {   # utilisation every 30 s into logs/; the mean is printed at the end
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu_${SLURM_JOB_ID}.csv" 2>/dev/null &
  GPU_LOG=$!; trap 'kill $GPU_LOG 2>/dev/null || true' EXIT
}
gpu_summary() {
  awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "Mean GPU use %.0f %% over %d samples\n", s / n, n }' \
    "logs/gpu_${SLURM_JOB_ID}.csv" || true
}

case "$MODE" in
  probe)
    need "$SIF_CPU" ""
    "${BASE[@]}" "$SIF_CPU" python scripts/probe_stereoradar.py --n "${1:-10}" ;;

  classical)
    need "$SIF_CPU" ""
    # one array task = one shard of the 136 cells, WORKERS cells at a time on this task's cores
    "${BASE[@]}" --env N="${N:-20}" --env PY=python --env WORKERS="${SLURM_CPUS_PER_TASK:-4}" \
      --env SHARD="${SLURM_ARRAY_TASK_ID:-0}" --env NSHARD="${SLURM_ARRAY_TASK_COUNT:-1}" \
      "$SIF_CPU" bash scripts/run_stereoradar_grid.sh ;;

  summary)
    need "$SIF_CPU" ""
    "${BASE[@]}" "$SIF_CPU" python scripts/summarize_stereoradar.py ;;

  mjx)
    need "$SIF_MJX" "mjx"
    gpu_log
    # Three seeds side by side on the one GPU: the pipeline is light, so this keeps utilisation up.
    PIDS=()
    for s in 0 1 2; do
      "${BASE[@]}" --nv --env XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 "$SIF_MJX" \
        python scripts/train_mjx_ppo.py --preset gpu --seed "$s" > "logs/mjx_train_s${s}_${SLURM_JOB_ID}.log" 2>&1 &
      PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=$?; done
    gpu_summary
    exit "$rc" ;;

  mjx-eval)
    need "$SIF_MJX" "mjx"
    S="${SLURM_ARRAY_TASK_ID:-0}"
    # CPU job: the policy is scored in the CPU MuJoCo scene; the cube it sees is the stereo estimate
    "${BASE[@]}" --env JAX_PLATFORMS=cpu "$SIF_MJX" \
      python scripts/eval_learned_mjx.py "checkpoints/learned/mjx_ppo_gpu_s$S" --episodes 200 --sensing stereoradar ;;

  isaac-smoke|isaac-train|isaac-eval)
    need "$SIF_ISAAC" "isaac"
    STEP="${MODE#isaac-}"
    gpu_log
    if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE "A100|H100|H200|B200"; then
      echo "Isaac Sim renders with RTX and needs an RT-core GPU (L40S, RTX Pro 6000); this node has none." >&2; exit 1
    fi
    # Caches and Kit state on node-local storage, exactly as in ncr_robot/train.slurm
    NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
    CACHE_ROOT="${NODE_TMP}/docker-isaac-sim-$SLURM_JOB_ID"
    H=/root; K=/isaac-sim
    mkdir -p "$CACHE_ROOT"/{cache/kit,cache/ov,cache/pip,cache/glcache,cache/computecache,cache/warp,tmp,logs,data,documents,kit-data}
    export APPTAINER_TMPDIR="$NODE_TMP" APPTAINER_CACHEDIR="$NODE_TMP/apptainer-cache"
    trap 'rm -rf "$CACHE_ROOT"; kill ${GPU_LOG:-0} 2>/dev/null || true' EXIT
    apptainer exec --nv --containall \
      --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=N --env PYTHONUNBUFFERED=1 --env WARP_CACHE_PATH=$H/.cache/warp \
      -B "$CACHE_ROOT/cache/warp:$H/.cache/warp:rw" -B "$CACHE_ROOT/tmp:/tmp:rw" \
      -B "$CACHE_ROOT/kit-data:$K/kit/data:rw" -B "$CACHE_ROOT/cache/kit:$K/kit/cache:rw" \
      -B "$CACHE_ROOT/cache/ov:$H/.cache/ov:rw" -B "$CACHE_ROOT/cache/pip:$H/.cache/pip:rw" \
      -B "$CACHE_ROOT/cache/glcache:$H/.cache/nvidia/GLCache:rw" -B "$CACHE_ROOT/cache/computecache:$H/.nv/ComputeCache:rw" \
      -B "$CACHE_ROOT/logs:$H/.nvidia-omniverse/logs:rw" -B "$CACHE_ROOT/data:$H/.local/share/ov/data:rw" \
      -B "$CACHE_ROOT/documents:$H/Documents:rw" -B "$PWD:/workspace/run:rw" \
      "$SIF_ISAAC" bash -lc "cd /workspace/run && /workspace/isaaclab/isaaclab.sh -p isaac/scripts/run_stack.py $STEP $* --headless"
    gpu_summary ;;

  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
echo "== $MODE finished"
