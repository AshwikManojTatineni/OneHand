"""Score an MJX-trained policy in the classical benchmark harness.

Physics: the CPU MuJoCo scene from xbody.scene.build_task (the cylinder post, Menagerie meshes), stepped with
mj_step. Layouts: the classical seeds (20261028 + episode, same region as scripts/eval_classical.py). Scoring:
xbody.stages.StageScorer with protocol.yaml thresholds, and the same post-contact metric. Observations are
computed by the training environment's own _obs on the live MuJoCo state, so they cannot drift from training.

Usage: python scripts/eval_learned_mjx.py checkpoints/learned/mjx_ppo_gpu_s0 [--episodes 20] [--sensing monolidar]
Writes results/learned/franka__mjx_ppo_<run>.json in the classical result format.

--sensing monolidar (hpc-mono-lidar branch): the policy is trained on the true cube pose, so it is not retrained. Instead
the cube position in its observation comes from the mono camera + base lidar estimate (xbody/classical/sensing_monolidar.py)
until the cube has moved 1 cm from where it started; from then on the true value is used (the cube is in the gripper and
follows the hand, which proprioception tracks). An episode where the camera never sees the cube scores stage 0.
Results go to results/monolidar/ instead of results/learned/.
"""
import argparse
import json
import pathlib
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xbody.bodies import SPECS  # noqa: E402
from xbody.scene import build_task, sample_layout  # noqa: E402
from xbody.stages import StageScorer, StepState  # noqa: E402
from xbody.stats import wilson  # noqa: E402


def load_policy(run, env):
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    cfg = json.loads((run / "config.json").read_text())
    params = brax_model.load_params(str(run / "params.pkl"))
    obs_size = int(env.observation_size)
    nets = ppo_networks.make_ppo_networks(obs_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=tuple(cfg["hidden"]))
    return jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--sensing", choices=["state", "monolidar"], default="state")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    from mujoco import mjx

    from xbody.learned.mjx_pick import FrankaPickPlacePost, default_config
    env = FrankaPickPlacePost(default_config())          # impl="jax": used for ids and the observation function
    policy = load_policy(run, env)
    obs_fn = jax.jit(env._obs)
    reward_fn = jax.jit(env._reward)   # only to carry the episode flags (e.g. "lifted") exactly as in training
    proto = yaml.safe_load(open(ROOT / "protocol.yaml"))
    spec = SPECS["franka"]
    m = build_task("franka")
    m.opt.timestep = env.sim_dt
    d = mujoco.MjData(m)
    cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    post = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "post")
    rb = {b for b in range(m.nbody) if b not in (0, env._cube)}
    robot_geoms = set(np.where(np.isin(m.geom_bodyid, list(rb)))[0]) - {post}
    jaws = [set(np.where(m.geom_bodyid == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b))[0]) for b in spec["jaw_bodies"]]
    stages, post_hits, est_err = [], [], []
    ml = rend = None
    if a.sensing == "monolidar":
        from xbody.bodies import robot_body_ids
        from xbody.classical.sensing_monolidar import MonoLidar, load_config
        scfg = load_config()
        look = scfg["camera"]["look_q"]["franka"]
        qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in spec["arm"]])
        rend = mujoco.Renderer(m, scfg["camera"]["height"], scfg["camera"]["width"])
    for ep in range(a.episodes):
        seed = 20261028 + ep
        cube_xy = sample_layout(np.random.default_rng(seed), "franka", region_y=(-0.08, 0.06))
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.asarray(env._q0)
        d.qpos[env._cube_q:env._cube_q + 3] = [cube_xy[0], cube_xy[1], 0.015]
        d.qpos[env._cube_q + 3:env._cube_q + 7] = [1, 0, 0, 0]
        d.ctrl[:] = np.asarray(env._ctrl0)
        mujoco.mj_forward(m, d)
        scorer = StageScorer(proto["stages"])
        sensed = None
        if a.sensing == "monolidar":
            ml = MonoLidar(m, d, m, robot_body_ids(m, spec), "franka", qadr, scfg, seed=seed)
            sensed, _, _, _ = ml.perceive(rend, np.array(look))
            if sensed is None:                       # the camera never saw the cube: nothing for the policy to go on
                stages.append(0); post_hits.append(False); est_err.append(float("nan"))
                print(f"episode {ep:2d}: cube not seen, stage 0", flush=True)
                continue
            est_err.append(1000 * float(np.linalg.norm(sensed[:2] - cube_xy)))
        start_xy = cube_xy.copy()
        info = {"reached": jp.zeros(()), "lifted": jp.zeros(()), "placed": jp.zeros(()), "last_act": jp.zeros(8)}
        hit, t = False, 0.0
        rng = jax.random.PRNGKey(ep)
        for k in range(env._config.episode_length):
            d_obs = d
            if sensed is not None and np.linalg.norm(d.qpos[env._cube_q:env._cube_q + 2] - start_xy) < 0.01:
                d_obs = mujoco.MjData(m)             # observation data with the cube where the sensors put it
                d_obs.qpos[:], d_obs.qvel[:], d_obs.ctrl[:] = d.qpos, d.qvel, d.ctrl
                d_obs.qpos[env._cube_q:env._cube_q + 2] = sensed[:2]
                mujoco.mj_forward(m, d_obs)
            mx = mjx.put_data(env.mj_model, d_obs)
            obs = obs_fn(mx, info)
            act, _ = policy(obs, rng)
            act = np.clip(np.asarray(act), -1, 1)
            arm = np.clip(d.ctrl[env._arm_act] + act[:7] * env._config.action_scale,
                          m.actuator_ctrlrange[env._arm_act, 0], m.actuator_ctrlrange[env._arm_act, 1])
            d.ctrl[env._arm_act] = arm
            d.ctrl[env._grip_act] = (act[7] + 1) / 2 * spec["gripper_open"]
            for _ in range(env.n_substeps):
                mujoco.mj_step(m, d)
                t += m.opt.timestep
            touch = [False, False]
            for i in range(d.ncon):
                c = d.contact[i]
                pair = {c.geom1, c.geom2}
                if post in pair and (pair & robot_geoms or cube_geom in pair):
                    hit = True
                if cube_geom in pair:
                    other = (pair - {cube_geom}).pop() if len(pair) == 2 else -1
                    touch = [touch[j] or other in jaws[j] for j in (0, 1)]
            R = d.xmat[env._hand].reshape(3, 3)
            tcp = d.xpos[env._hand] + R @ np.asarray(env._tcp_off)
            cube = d.xpos[env._cube].copy()
            _, info = reward_fn(mjx.put_data(env.mj_model, d), info, jp.asarray(act))
            scorer.update(StepState(t=t, tcp=tcp, obj=cube, obj_vel=float(np.linalg.norm(d.cvel[env._cube][3:])),
                                    both_jaws_touch=all(touch), jaws_open=bool(d.ctrl[env._grip_act] >= 0.9 * spec["gripper_open"]),
                                    table_z=0.015, container_xy=np.asarray(env._plate), container_r=0.05))
        stages.append(scorer.stage)
        post_hits.append(hit)
        print(f"episode {ep:2d}: stage {scorer.stage}  post contact {hit}", flush=True)
    succ = int(sum(s == 5 for s in stages))
    lo, hi = wilson(succ, len(stages))
    out = {"body": "franka", "method": f"mjx_ppo:{run.name}", "episodes": len(stages), "success": succ,
           "rate": succ / len(stages), "ci": [lo, hi], "stages": stages, "mean_stage": float(np.mean(stages)),
           "post_contact_rate": float(np.mean(post_hits)), "not_applicable": ""}
    if a.sensing == "monolidar":
        out["sensing"] = "monolidar"
        out["mono_cube_err_mm"] = float(np.nanmean(est_err)) if est_err else None
        out["method"] += ":monolidar"
    res = ROOT / ("results/monolidar" if a.sensing == "monolidar" else "results/learned")
    res.mkdir(parents=True, exist_ok=True)
    suffix = "_monolidar" if a.sensing == "monolidar" else ""
    (res / f"franka__mjx_ppo_{run.name}{suffix}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "stages"}))


if __name__ == "__main__":
    main()
