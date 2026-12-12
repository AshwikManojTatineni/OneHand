# Running on NYU Torch: gripper stereo + forearm radar (branch `hpc-stereo-adar`)

One sensing configuration, nothing else (`config/sensing_stereoradar.yaml`):

- **A stereo RGB pair on top of the gripper** (`stereo_l`, `stereo_r`, rectified, baseline 5 cm on the Franka, 3 cm on
  the SO-101). It finds the cube from disparity, with no table-plane assumption, and gives a depth map.
- **One mmWave radar (ADAR-class phased array) on the forearm.** Field of view 120 x 60 degrees, resolution cells 5 x 10
  degrees x 2 cm, range 0.05 to 3 m. It sees the post, the table and the arm's own wrist and gripper (self-scan).

The previous configuration (mono wrist camera + base lidar) stays on branch `hpc-mono-lidar`. Other sensor combinations
are left alone (`results/selfmodel_sensors*/` keep their numbers).

Task everywhere: pick a 3 cm cube, place it on the plate behind the post, scored with the `protocol.yaml` stages on the
classical seeds (20261028 + episode).

## Setup (once)

Cluster layout copied from `ncr_robot` and `ncr_pegasus`: code in `$HOME`, images and assets in
`/scratch/$USER/onehand_work`, every Python dependency inside an Apptainer image, setup and runtime as separate jobs,
Isaac Lab from the NGC image. Account `torch_pr_742_tandon_advanced` (one place to change: `hpc/env.sh`).

```bash
ssh at6287@login.torch.hpc.nyu.edu
cd $HOME && git clone -b hpc-stereo-adar https://github.com/AshwikManojTatineni/OneHand.git && cd OneHand
./install.sh mjx isaac        # CPU job, about 1 to 2 h: cpu image, mjx image, Isaac Lab image, Menagerie robots
```

## Run

| Command | Where | What |
| --- | --- | --- |
| `./run.sh probe` | CPU, 10 min | sensing check on both robots: stereo cube error, post points, radar self-scan |
| `./run.sh classical` | CPU array, 6 x 16 cores | the S1 decision tree, 136 cells x 20 episodes, `input=stereoradar` -> `results/stereoradar/` |
| `./run.sh summary` | CPU, 5 min | `results/stereoradar/SUMMARY.md`, next to the point-cloud result of each cell |
| `./run.sh mjx` | 1 GPU, then 3 CPU evals | 3 PPO seeds side by side on one GPU; evaluated with the cube position from the stereo estimate |
| `./run.sh isaac smoke` | 1 L40S, under 30 min | builds the Isaac task with the two sensors and prints what they return (first test of `isaac/onehand_isaac/sensors.py`) |
| `./run.sh isaac train` | 1 L40S | Isaac Lab PPO (4096 envs, 1500 iterations) |
| `./run.sh isaac eval --checkpoint ...` | 1 L40S | PPO checkpoint, or `--stack route_a:<id>` / `route_c:<id>` through an adapter |

Torch cancels GPU jobs whose utilisation stays low, so everything CPU-bound runs in CPU jobs and the GPU jobs pack work
(3 seeds on one GPU, 4096 environments). Isaac Sim needs RT cores: L40S (or RTX Pro 6000), not A100, H100, H200 or B200.

## What is tested and what is not

| Part | State |
| --- | --- |
| Stereo + radar sensing, `input=stereoradar` in the classical pipeline | Run locally over the 20 evaluation layouts (`scripts/probe_stereoradar.py --n 20`). Cube seen 20/20 on each robot; stereo cube error mean 1.9 mm, max 4.9 mm (Franka) and mean 1.7 mm, max 5.1 mm (SO-101). Radar: about 2,300 detections per look, 345 (Franka) / 467 (SO-101) on the arm, 18 / 47 on the post; self-scan residual 14 / 11 mm. On the Franka the stereo pair also sees the post (about 1,100 points). `tests/test_stereoradar.py` passes (8 tests, run per robot) |
| Classical cells with the local planner | Not runnable with the default planner on Windows (no OMPL wheel); checked with `planner=lazyprm`, few episodes: default world SO-101 5/6, Franka 6/6; voxel 2/4 on both (point-cloud input on the same layouts: 3/4); tsdf SO-101 1/4 (point cloud 1/4); esdf, mesh, pose on the Franka 4/4 each. Small samples: these only show the pipeline runs end to end |
| Grid script, Slurm scripts, container definitions | Syntax-checked only. Never run on Torch: expect fixes on the first `./install.sh` and `./run.sh probe` |
| MJX evaluation with the sensed cube position | Not run |
| Isaac sensors, `run_stack.py` | Syntax-checked only; Isaac Lab API names unverified (see the header of `sensors.py`) |
| Route A and C checkpoints | Registry and adapter interface only (`isaac/stacks.yaml`, `isaac/onehand_isaac/adapters/base.py`); no adapter is written |

## Choices to know about

- **Look pose.** The arm first moves to a hover pose where the stereo pair sees the whole cube region (`look_q`). That
  move is not simulated and not charged to the episode (in MuJoCo). The radar measures from the same pose.
- **Stereo model.** The matcher is not simulated: depth = f x baseline / disparity with 0.25 px disparity noise,
  a 1 px minimum disparity, 2% holes, 1.5 m maximum. The cube comes from the red-blob centroids in both images; its z is
  then set to the table (the cube rests on it), x and y come from the stereo point.
- **Stereo self-filter.** The belief arm is rendered from the belief camera pose; stereo pixels at that depth are the
  arm and are removed.
- **Radar model.** Rays on a 1 degree grid, merged per resolution cell (every occupied range bin of a beam is one
  detection), range noise 1 cm, angle noise 1 degree, detection probability 0.9, 4 frames. Not simulated: multipath,
  ghost targets, Doppler, radar cross-section by material.
- **Radar self-scan.** A detection is the arm when the belief model's ray along it hits a robot link at that range, or
  when it lies within 5 cm of the belief arm's surface (radar angles are too coarse for the ray test alone on thin
  links). Floor returns are removed with a cut that grows with range (angle noise lifts far floor points), and points
  outside the workspace box are dropped.
- **Radar mount** (Franka `link4`, SO-101 `lower_arm`): on the forearm surface, aimed between the gripper and the
  post/cube region at the look pose. At other poses it points elsewhere; only the look-pose measurement is used.
- **Grid.** `world=tsdf` is in (it fuses the stereo depth map). Left out: `tracking=ibvs/pbvs/vs25` (they read the old
  single wrist camera's exact depth and are not wired to the stereo pair) and `input=known/camera`.

## Rough cost (my estimate, not measured)

Classical grid about 2,640 episodes at 3 to 12 s each: 4 to 9 core-hours, under an hour of wall time on the array.
MJX 3 seeds on one GPU: a few GPU-hours. Isaac Lab PPO 1500 iterations on one L40S: a few GPU-hours.
The 13 Route A and C checkpoints are the large part and need their adapters first.
