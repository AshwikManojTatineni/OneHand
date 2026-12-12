# Running on NYU Torch: mono camera + base lidar (branch `hpc-mono-lidar`)

One sensing configuration, nothing else: **a monocular RGB camera on the gripper and one lidar on a mast at the base**
(`config/sensing_monolidar.yaml`). The lidar maps the room and the arm itself; the camera gives bearing only (no depth).
Stereo, depth cameras, the scene camera and every other sensor combination are left alone
(`results/selfmodel_sensors*/` keep their numbers).

Task everywhere: pick a 3 cm cube, place it on the plate behind the post, scored with the `protocol.yaml` stages on the
classical seeds (20261028 + episode).

## Setup (once)

Cluster layout copied from `ncr_robot` and `ncr_pegasus`: code in `$HOME`, images and assets in
`/scratch/$USER/onehand_work`, every Python dependency inside an Apptainer image, setup and runtime as separate jobs,
Isaac Lab 2.3.2 from the NGC image. Account `torch_pr_742_tandon_advanced` (one place to change: `hpc/env.sh`).

```bash
ssh at6287@login.torch.hpc.nyu.edu
cd $HOME && git clone -b hpc-mono-lidar https://github.com/AshwikManojTatineni/OneHand.git && cd OneHand
./install.sh mjx isaac        # CPU job, about 1 to 2 h: cpu image, mjx image, Isaac Lab image, Menagerie robots
```

## Run

| Command | Where | What |
| --- | --- | --- |
| `./run.sh probe` | CPU, 10 min | sensing check on both robots: cube error, post points, arm self-scan |
| `./run.sh classical` | CPU array, 6 x 16 cores | the S1 decision tree, 134 cells x 20 episodes, `input=monolidar` -> `results/monolidar/` |
| `./run.sh summary` | CPU, 5 min | `results/monolidar/SUMMARY.md`, next to the point-cloud result of each cell |
| `./run.sh mjx` | 1 GPU, then 3 CPU evals | 3 PPO seeds side by side on one GPU; evaluated with the cube position from the mono + lidar estimate |
| `./run.sh isaac smoke` | 1 L40S, under 30 min | builds the Isaac task with the two sensors and prints what they return (first test of `isaac/onehand_isaac/sensors.py`) |
| `./run.sh isaac train` | 1 L40S | Isaac Lab PPO (4096 envs, 1500 iterations) |
| `./run.sh isaac eval --checkpoint ...` | 1 L40S | PPO checkpoint, or `--stack route_a:<id>` / `route_c:<id>` through an adapter |

Torch cancels GPU jobs whose utilisation stays low, so everything CPU-bound runs in CPU jobs and the GPU jobs pack work
(3 seeds on one GPU, 4096 environments). Isaac Sim needs RT cores: L40S (or RTX Pro 6000), not A100, H100, H200 or B200.

## What is tested and what is not

| Part | State |
| --- | --- |
| Mono + lidar sensing, `input=monolidar` in the classical pipeline | Run locally on both robots over the 20 evaluation layouts (`scripts/probe_monolidar.py --n 20`): cube seen 20/20 on each; mono cube error mean 1.3 mm, max 5.0 mm (Franka) and mean 0.9 mm, max 2.5 mm (SO-101); lidar post points 40 (Franka, thin) and 266 (SO-101); `tests/test_monolidar.py` passes (run per robot, see its docstring) |
| One classical cell with the default planner | Not runnable on Windows (no OMPL wheel); checked locally with `planner=lazyprm`: SO-101 3/4 and Franka 4/4 against 3/4 and 4/4 for the point-cloud input on the same layouts |
| Grid script, Slurm scripts, container definitions | Syntax-checked only. Never run on Torch: expect fixes on the first `./install.sh` and `./run.sh probe` |
| MJX evaluation with the sensed cube position | Syntax-checked only |
| Isaac sensors, `run_stack.py`, scoring refactor | Syntax-checked only; Isaac Lab API names unverified (see the header of `sensors.py`) |
| Route A and C checkpoints | Registry and adapter interface only (`isaac/stacks.yaml`, `isaac/onehand_isaac/adapters/base.py`); no adapter is written |

## Choices to know about

- **Franka look pose.** Its home pose sees the cube in only 5 of 12 layouts, so the arm first moves to a hover pose
  (`look_q` in the config). That move is not simulated and not charged to the episode. The SO-101 look pose was tuned on
  layouts from seeds 9100000+, disjoint from the evaluation seeds.
- **Cube position** comes from one image: red-blob centroid, ray with the belief-model camera pose, table plane.
- **Lidar mast** is beside the base (behind the Franka base the arm hides the post completely).
- **Self-scan.** Each lidar return is ray-cast through the belief model; returns on a belief link are the arm itself and are removed from
  the obstacle map. Their residual is logged (`lidar_self_rms_mm`); with a perfect model it equals the range noise (10 mm), and it grows with calibration error.
- **Left out of the grid:** `world=tsdf` (needs depth images) and `tracking=ibvs/pbvs/vs25` (read a depth image), `input=known/camera`.
- The plate position is taken from the task as in every other cell.

## Rough cost (my estimate, not measured)

Classical grid about 2,600 episodes at 5 to 12 s each: 4 to 8 core-hours, under an hour of wall time on the array.
MJX 3 seeds on one GPU: a few GPU-hours. Isaac Lab PPO 1500 iterations on one L40S: a few GPU-hours. First stage in total: roughly 6 to 12 GPU-hours.
The 13 Route A and C checkpoints are the large part and need their adapters first.
