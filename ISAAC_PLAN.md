# Everything in Isaac Sim: experiment setup and workflow per stack (for review, nothing implemented yet)

Branch `hpc-stereo-adar`. One sensing config only: a stereo RGB pair on top of the gripper + one mmWave radar (ADAR-class)
on the forearm (`config/sensing_stereoradar.yaml`). Estimates of effort and GPU time are mine, not measured.

## 0. Decisions I need from you before I change anything

| # | Decision | Options | My recommendation |
| --- | --- | --- | --- |
| D1 | Isaac Lab version | 2.3.2 (Isaac Sim 5.1) or 3.0.0 (Isaac Sim 6.2) | **3.0.0 for everything with a camera.** The Pegasus notes say Sim 5.1 RTX crashes on the Torch L40S driver and 6.2 renders. The wrist camera needs RTX. `install.slurm` currently pulls only 2.3.2; it must pull 3.0.0. Isaac Lab 3.0 differs from 2.3.2 in env code, so the existing env needs a port. |
| D2 | How the classical stack (S1) moves into Isaac | (a) Isaac is the real world; planning, IK and world models keep using the MuJoCo model as a kinematics and collision library (the "belief" arm). (b) Rewrite planners on Isaac collision queries. | **(a).** Reuses 2,300 lines of tested planning and control code. Only perception input and execution change. |
| D3 | Size of the S1 grid in Isaac | all 134 cells x 20 episodes, or about 25 representative cells | **Representative first** (one swap per layer, both robots), full grid after it works. Each cell needs sequential CPU planning per episode, so Isaac's parallel envs help little. |
| D4 | SO-101 in Isaac | write URDF-to-USD asset, or Franka only | **Write the asset.** Franka vs SO-101 is the point of the benchmark. Isaac Lab ships no SO-101. About 1 to 2 days. |
| D5 | MuJoCo results | keep as reference, or drop | **Keep** `results/classical/` as the MuJoCo reference. MJX PPO is dropped from this plan (MJX is MuJoCo by definition); replaced by Isaac Lab PPO. |
| D6 | Protocol gates G0 to G3 and the 7 rungs x 7 interfaces | run all, or reduce | **Reduce to interfaces K and K+P** (kinematic conversion, with and without planning); V and S interfaces are sensor swaps, which this branch fixes. Gate G1 asks for a published score on the checkpoint's own body, which a LIBERO checkpoint cannot give inside our Isaac task. I would replace it with "scripted expert reaches 0.90 in Isaac" (G0) only. |
| D7 | PPO trained on state vs on sensed state | train on true cube pose, evaluate with the sensed estimate (as in the MJX evaluator); or train with estimate noise | **Train on true pose, evaluate with the sensor estimate.** Keeps training sensor-free and cheap. |
| D8 | Does the arm really move to the look pose in Isaac | yes (time counted) or teleport as in MuJoCo | **Yes, really move**, and count the time. It removes a simplification the MuJoCo runs have. |

## 1. Common experiment setup (every stack)

| Item | Value |
| --- | --- |
| Task | Pick a 3 cm cube (30 g, friction 1.5) and place it on a 5 cm radius plate behind a 12 cm post (r 1.5 cm). Layout numbers from `results/learned/layouts_*.json`, exported from the classical builder. |
| Robots | Franka (7 joints, layout offset applied) and SO-101 (5 joints), same layouts in the base frame |
| Layouts | Cube xy drawn from the classical region with seed `20261028 + episode`; same seeds for every stack |
| Episodes | Screening 50 per cell, final 200 per cell (`protocol.yaml`) |
| Scoring | Five stages: reach within 3 cm; grasp held 0.5 s; lift 5 cm for 1 s; cube over plate; placed, jaws open, at rest 0.5 s. Finger-cube contact sensors for "both jaws touch"; post contact is geometric in Isaac |
| Statistics | Wilson 95%, exact McNemar and Wilcoxon (paired on seeds), Holm correction |
| Stereo pair | Two rectified RGB cameras on top of the gripper, 640 x 480, baseline 5 cm (Franka) / 3 cm (SO-101); depth from the stereo error model (disparity noise 0.25 px) |
| Radar | One mmWave radar on the forearm (Franka link4, SO-101 lower_arm), aimed at the gripper and the post/cube region at the look pose; FOV 120 x 60 degrees, cells 5 x 10 degrees x 2 cm, range 0.05 to 3 m, 1 cm and 1 degree noise, detection probability 0.9 |
| Sensing outputs | Cube position: red-blob centroids in both images -> disparity -> 3-D point. Obstacles: radar detections plus stereo depth points. Arm self-scan: radar detections on the belief arm (ray test or within 5 cm of its surface); stereo pixels matching the rendered belief arm |
| Look pose | Arm moves to a hover pose where the stereo pair sees the whole cube region (values in the config) |
| Output per cell | One JSON in the classical result format: success k/n, Wilson interval, stage list, post-contact rate, sensing errors |
| Cluster | Torch, account `torch_pr_742_tandon_advanced`, Apptainer images in `/scratch`, GPU = L40S (RT cores needed) |

## 2. Workflow per stack

### Stack A: sensing check in Isaac (first thing to run)

1. `./run.sh isaac smoke`: build the task with both sensors, 64 envs, step 200 zero actions.
2. For each env: compare the stereo cube position to the true one (pass: mean error under 5 mm, no missing cube over 200 layouts); count radar detections on the post (pass: at least 10) and on the arm (pass: arm visible, or `LIDAR_SEES_ARM=False` reported).
3. Print image means, stereo valid fraction, radar detections per env, camera and radar timing; fix API errors.

Review points: radar model (ray caster merged per cell, versus RTX radar), stereo mount transform copied from MuJoCo, D1.

### Stack B: classical decision tree (S1) in Isaac

1. Start: one Isaac process per Slurm shard, `num_envs` equal to the episodes of one cell (20), all 20 layouts reset at once.
2. Per episode, on the CPU: build the belief model (nominal MuJoCo model), look pose -> really move arm in Isaac, then sense (stereo + radar as above).
3. Plan with the chosen method (world model, endpoint IK, planner, timing) on the belief model; one planner process per env.
4. Execute: joint targets (position servo) or torques (control laws that need them) sent to the Isaac articulation at 50 Hz outer rate, inner loop for torque laws; gripper command; read back joint state.
5. Score every step with `scoring.py` stages; write the cell JSON.
6. Next cell reuses the same Isaac process.

What differs from MuJoCo and breaks comparability: physics (PhysX), contact model, actuator model, Franka collision shapes. Gripper and friction need calibration so the scripted expert passes (gate G0) before any cell is trusted.

Review points: D2, D3, D8; torque access on the SO-101 asset (position servos only on the real one).

### Stack C: PPO trained in Isaac Lab

1. Train: 4096 envs, 1500 iterations, state observations (49 numbers), 3 seeds (0 to 2). Reward terms as in the MJX route (`pick_place_post_env.py`).
2. Eval A: 200 layouts, true cube pose in the observation.
3. Eval B: 200 layouts, cube pose in the observation replaced by the sensor estimate until the cube moves 1 cm, then the true value (cube is carried).
4. Report A and B side by side; difference = cost of sensing.

Review points: D1 (training headless can stay on 2.3.2, but Eval B needs the camera, so 3.0.0), D7. SO-101 PPO only after D4.

### Stack D: Route A, nine frozen checkpoints (VLAs, world-action models, JEPA world model)

1. Download and hash the checkpoint (`registry/checkpoints.yaml`); gated models (GR00T needs Cosmos-Reason2) need access first.
2. Adapter (`isaac/onehand_isaac/adapters/`): load weights, take the left stereo RGB image + proprio + instruction ("pick up the cube and place it on the plate"), output an action chunk.
3. Convert end-effector deltas to joint targets with interface K (body-agnostic IK, variants newton / dls / hqp); optional K+P adds the planner.
4. Run 200 envs in lock step, one chunk at a time; same seeds and scoring.
5. Save the cell JSON; paired statistics against the other stacks.

World models (JEPA-WM): need a goal image and a planner (CEM) around the latent model; I would render the goal image from the placed-cube scene.

Review points: D6; whether adapters use the checkpoints' own camera conventions (resolution, history) since LIBERO uses different cameras from ours; gated licences.

### Stack E: Route C, four checkpoints (V-JEPA 2-AC, pi0.5-DROID, MolmoAct2-SO101, GR00T-PickOrange)

Same workflow as D. Two of the four target the SO-101 and need D4. V-JEPA 2-AC is the world-model case (planner and goal image).

### Not in Isaac

| Item | Fate |
| --- | --- |
| MJX PPO | Dropped from the plan (D5) |
| MuJoCo S1 grid | Kept as the reference result (D5) |
| Route B TD-MPC2 policies | Untouched, state-based, run in ManiSkill on CPU |
| Instant Policy | Closed binary, needs your approval |
| Stereo and other sensors | Untouched |

## 3. Rough effort and GPU time (estimates)

| Stack | Engineering | GPU time |
| --- | --- | --- |
| Port to Isaac Lab 3.0 plus sensing check (A) | 2 to 3 days | under 1 GPU-hour |
| SO-101 asset (D4) | 1 to 2 days | none |
| Classical in Isaac (B), about 25 cells x 2 robots x 50 episodes | 4 to 6 days | 5 to 15 GPU-hours |
| PPO (C), 3 seeds + evals | 1 to 2 days | 6 to 12 GPU-hours |
| Route A (D), 9 checkpoints | 5 to 8 days | 50 to 150 GPU-hours |
| Route C (E), 4 checkpoints | 3 to 5 days | 20 to 60 GPU-hours |

## 4. What I would change in the repo after your review

`install.slurm` (pull Isaac Lab 3.0.0), `isaac/onehand_isaac/` (port the env and sensors to 3.0, SO-101 asset, adapters),
a new `isaac/classical_bridge/` (Isaac as the world for the S1 pipeline), `isaac/scripts/run_stack.py` (grid and stack modes),
`run.sh` and `run.slurm` (modes for each stack), and `isaac/stacks.yaml` and `HPC.md` (statuses).
Nothing outside `isaac/`, the Slurm files and the docs would change; the MuJoCo code stays as it is.

## 5. Review checklist

- [ ] D1 to D8 answered
- [ ] Common setup in section 1 matches what you want to claim
- [ ] Pass criteria of the sensing check (stack A)
- [ ] Which checkpoints to run first (my suggestion: pi0.5, OpenVLA-OFT, GR00T, VLA-JEPA, V-JEPA 2-AC)
