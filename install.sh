#!/usr/bin/env bash
# One-time CPU setup job. Usage: ./install.sh [mjx] [isaac]    (cpu image + assets are always built)
source "$(dirname "$0")/hpc/env.sh"
mkdir -p logs
sbatch --job-name="onehand_install" --account="$ONEHAND_ACCOUNT" --mail-user="${USER}@nyu.edu" install.slurm "$@"
