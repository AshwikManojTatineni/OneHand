# Shared by install.sh / run.sh / install.slurm / run.slurm. Edit here, not in the scripts.
#
# Same cluster workflow as ncr_robot and ncr_pegasus: code in $HOME (backed up), big files in /scratch,
# every Python dependency inside an Apptainer image (no conda or pip environments in $HOME), setup and runtime
# are separate jobs, Isaac Lab runs from the NGC image.
export ONEHAND_ACCOUNT="${ONEHAND_ACCOUNT:-torch_pr_742_tandon_advanced}"   # the account that worked for ncr_robot
export ONEHAND_WORK="/scratch/$USER/onehand_work"                           # purged after 60 days without access
export ONEHAND_SIF="$ONEHAND_WORK/sif"
export ONEHAND_MENAGERIE="$ONEHAND_WORK/mujoco_menagerie"
export ONEHAND_ISAACLAB_TAG="2.3.2"                                         # same Isaac Lab as ncr_robot

# GPU types. The low-utilisation killer on Torch cancels GPU jobs that sit idle, so GPU modes pack their work:
# MJX trains 3 seeds side by side on one GPU; Isaac Lab uses 4096 environments. Everything CPU-bound runs in a CPU job.
export ONEHAND_MJX_GPU="l40s|h200"        # JAX / MuJoCo Warp: any recent CUDA GPU
export ONEHAND_ISAAC_GPU="l40s"           # Isaac Sim needs RT cores: L40S (or RTX Pro 6000); not A100/H100/H200/B200
