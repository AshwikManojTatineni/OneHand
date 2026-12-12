#!/usr/bin/env bash
# Submit OneHand jobs on Torch (gripper stereo + forearm radar branch). Usage:
#   ./run.sh probe                  CPU, 10 min: sensing probe on both bodies (stereo cube error, radar self-scan, post points)
#   ./run.sh classical [N]          CPU array, 6 shards x 16 cores: the S1 decision-tree grid, input=stereoradar, N episodes/cell
#   ./run.sh summary                CPU, 5 min: results/stereoradar/SUMMARY.md from the grid output
#   ./run.sh mjx                    ONE L40S/H200: 3 MJX PPO seeds side by side, then 3 CPU evals (stereo cube estimate)
#   ./run.sh isaac smoke|train|eval Isaac Lab, ONE L40S (needs ./install.sh isaac)
# Everything CPU-bound runs in CPU jobs: Torch cancels GPU jobs whose utilisation stays low.
source "$(dirname "$0")/hpc/env.sh"
mkdir -p logs
ACC=(--account="$ONEHAND_ACCOUNT" --mail-user="${USER}@nyu.edu")
SUB=(sbatch --parsable "${ACC[@]}")
MODE="${1:-}"; [ "$#" -gt 0 ] && shift

case "$MODE" in
  probe)
    "${SUB[@]}" --job-name=oh_probe --cpus-per-task=2 --mem=8GB --time=00:20:00 run.slurm probe "$@" ;;
  classical)
    N="${1:-20}"
    "${SUB[@]}" --job-name=oh_classical --array=0-5 --cpus-per-task=16 --mem=24GB --time=06:00:00 \
      --export="ALL,N=$N" run.slurm classical ;;
  summary)
    "${SUB[@]}" --job-name=oh_summary --cpus-per-task=2 --mem=4GB --time=00:10:00 run.slurm summary ;;
  mjx)
    T=$("${SUB[@]}" --job-name=oh_mjx --gres=gpu:1 --constraint="$ONEHAND_MJX_GPU" --cpus-per-task=12 --mem=48GB \
      --time=08:00:00 --comment="preemption=yes;requeue=true" run.slurm mjx "$@")
    E=$("${SUB[@]}" --job-name=oh_mjx_eval --array=0-2 --cpus-per-task=4 --mem=16GB --time=04:00:00 \
      --dependency=afterok:"${T%%;*}" run.slurm mjx-eval)
    echo "train ${T%%;*} -> eval ${E%%;*}" ;;
  isaac)
    STEP="${1:?usage: ./run.sh isaac smoke|train|eval}"; shift
    TIME=02:00:00; [ "$STEP" = train ] && TIME=06:00:00
    "${SUB[@]}" --job-name="oh_isaac_$STEP" --gres=gpu:1 --constraint="$ONEHAND_ISAAC_GPU" --cpus-per-task=10 \
      --mem=32GB --time=$TIME run.slurm "isaac-$STEP" "$@" ;;
  *)
    sed -n '2,9p' "$0"; exit 1 ;;
esac
