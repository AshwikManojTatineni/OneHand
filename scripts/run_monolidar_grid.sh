#!/usr/bin/env bash
# Classical (S1) decision-tree grid with the single mono-camera + base-lidar sensing config (input=monolidar).
# Same cells as scripts/run_classical_grid.sh, every one run with input=monolidar. Results: results/monolidar/.
#
#   N       episodes per cell (default 20; MPC / NMPC / LQG cells use NSLOW, default 10)
#   PY      python to use (default python3; on Torch it is the one inside the container)
#   WORKERS parallel cells inside this process (default: all cores Slurm gave the job, else 4)
#   SHARD / NSHARD  run only cells with index % NSHARD == SHARD (Slurm array task id / array size)
#   LIST=1  print the cells and exit
#
# Left out, and why:
#   input=known, input=camera  these ARE the input layer; this branch fixes it to monolidar
#   world=tsdf                 fuses depth images; mono camera + lidar has none (pipeline reports not_applicable)
#   tracking=ibvs/pbvs/vs25    the visual-servo laws read a rendered depth image at the cube; a monocular camera has none
cd "$(dirname "$0")/.."
N=${N:-20}; NSLOW=${NSLOW:-10}; PY=${PY:-python3}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
SHARD=${SHARD:-${SLURM_ARRAY_TASK_ID:-0}}; NSHARD=${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}
export XBODY_RESULTS_DIR=${XBODY_RESULTS_DIR:-results/monolidar}
mkdir -p "$XBODY_RESULTS_DIR"

cells=( ""
  world=octomap world=voxel world=esdf world=mesh world=pose
  endpoint=analytic endpoint=newton endpoint=lm endpoint=ccd endpoint=taught
  planner=prm planner=prmstar planner=lazyprm planner=rrt planner=rrtstar planner=informedrrtstar planner=est
  planner=kpiece planner=kinorrt planner=sst planner=astar planner=dijkstra planner=lattice planner=chomp
  planner=stomp planner=trajopt planner=potential planner=dampers planner=straight
  timing=topp timing=totg timing=iptp timing=trapezoid timing=scurve timing=ruckig
  tracking=cart tracking=carttorque tracking=admittance
  "tracking=cart conversion=dls" "tracking=cart conversion=pinv" "tracking=cart conversion=jinv"
  "tracking=cart conversion=jtrans" "tracking=cart conversion=qp" "tracking=cart conversion=cbf"
  control=p control=pd control=pid control=pdg control=ct control=lqr control=smc control=hinf control=backstep
  control=slotine control=mrac control=jimp control=passivity
  "tracking=carttorque control=cimp" "tracking=carttorque control=force" "tracking=carttorque control=hybrid"
  "tracking=carttorque control=ptask" actuator=cascade actuator=torque )
slow=( control=lqg control=mpc control=nmpc )

jobs=()
for b in franka so101; do
  for c in "${cells[@]}"; do jobs+=("$b $N input=monolidar $c"); done
  for c in "${slow[@]}"; do jobs+=("$b $NSLOW input=monolidar $c"); done
done
if [ -n "$LIST" ]; then printf '%s\n' "${jobs[@]}"; echo "${#jobs[@]} cells"; exit 0; fi

# resume: skip cells whose result file exists (same naming as scripts/eval_classical.py); then take this shard
todo=(); i=0
for j in "${jobs[@]}"; do
  set -- $j; b=$1; shift 2
  tag=$(printf '%s\n' "$@" | sed 's/=/-/' | paste -sd_ -)
  if [ $((i % NSHARD)) -eq "$SHARD" ] && [ ! -f "$XBODY_RESULTS_DIR/${b}__${tag}.json" ]; then todo+=("$j"); fi
  i=$((i + 1))
done
echo "shard $SHARD/$NSHARD: ${#todo[@]} cells to run of ${#jobs[@]} total, $WORKERS at a time"
printf '%s\n' "${todo[@]}" | xargs -P "$WORKERS" -I{} sh -c "$PY scripts/eval_classical.py {} > /dev/null 2>&1; echo \"done: {}\""
echo MONOLIDAR_GRID_SHARD_DONE
