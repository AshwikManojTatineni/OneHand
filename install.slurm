#!/bin/bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=logs/install_%j.out
#SBATCH --error=logs/install_%j.err
# Account comes from install.sh (--account), like the ncr_robot install job. No GPU: builds and downloads need none.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
mkdir -p "$ONEHAND_SIF"
export APPTAINER_CACHEDIR="$ONEHAND_WORK/apptainer-cache"
unset SINGULARITY_CACHEDIR
NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_TMPDIR="$NODE_TMP/apptainer-$SLURM_JOB_ID"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR" "$ONEHAND_SIF"/*.sif.part' EXIT
df -h "$APPTAINER_TMPDIR" "$ONEHAND_WORK"

build() {   # build <name> <def file>   (skipped when the image exists; delete the .sif to rebuild)
  local sif="$ONEHAND_SIF/$1.sif"
  if [ ! -f "$sif" ]; then
    apptainer build --fakeroot --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}" "$sif.part" "$2"
    mv "$sif.part" "$sif"
  fi
  ls -lh "$sif"
}

build onehand_cpu hpc/containers/onehand_cpu.def
for what in "$@"; do
  case "$what" in
    mjx) build onehand_mjx hpc/containers/onehand_mjx.def ;;
    isaac)
      SIF="$ONEHAND_SIF/isaac-lab_${ONEHAND_ISAACLAB_TAG}.sif"
      if [ ! -f "$SIF" ]; then   # same pull as ncr_robot/install.slurm
        apptainer build --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}" "$SIF.part" \
          "docker://nvcr.io/nvidia/isaac-lab:${ONEHAND_ISAACLAB_TAG}"
        mv "$SIF.part" "$SIF"
      fi
      ls -lh "$SIF" ;;
    *) echo "unknown install target: $what (use mjx and/or isaac)" >&2; exit 2 ;;
  esac
done

# MuJoCo Menagerie: only the two robots the benchmark uses (README: sparse checkout), kept in scratch and bound in.
if [ ! -d "$ONEHAND_MENAGERIE/franka_emika_panda" ]; then
  rm -rf "$ONEHAND_MENAGERIE"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie "$ONEHAND_MENAGERIE"
  git -C "$ONEHAND_MENAGERIE" sparse-checkout set franka_emika_panda robotstudio_so101
fi
du -sh "$ONEHAND_MENAGERIE"

# Unit tests inside the CPU image: proves the image has every dependency the classical stack imports.
apptainer exec --containall --cleanenv -B "$PWD:/workspace/run:rw" \
  -B "$ONEHAND_MENAGERIE:/workspace/run/assets/mujoco_menagerie:ro" --pwd /workspace/run \
  "$ONEHAND_SIF/onehand_cpu.sif" python -c "import mujoco, osqp, ruckig, toppra, ompl, cv2, scipy; print('imports ok, mujoco', mujoco.__version__)"
echo "install done"
