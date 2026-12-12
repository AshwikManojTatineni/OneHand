"""One entry point for every stack that runs in Isaac Lab under the gripper stereo + forearm radar config.

  smoke  Build the task with the two sensors, step random actions, print what each sensor returns. First thing to run
         on the cluster: it is the test of isaac/onehand_isaac/sensors.py.      ./run.sh isaac smoke
  train  PPO in Isaac Lab (delegates to isaac/scripts/run.py).                    ./run.sh isaac train
  eval   PPO checkpoint (--checkpoint) or any adapter stack (--stack route_a:pi05_libero) scored with the protocol
         stages on the classical seeds. Adapter stacks without an adapter fail early with what is missing.
                                                                                   ./run.sh isaac eval --stack ...

Stack ids and their status: isaac/stacks.yaml.
"""
import argparse
import json
import pathlib
import runpy
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "isaac"))

if len(sys.argv) < 2 or sys.argv[1] not in ("smoke", "train", "eval"):
    raise SystemExit(__doc__)
MODE = sys.argv[1]
ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--stack", default="ppo")
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
known, rest = ap.parse_known_args()


def stack_entry(stack):
    """('ppo', None) or ('route_a', checkpoint dict) looked up in isaac/stacks.yaml."""
    import yaml
    reg = yaml.safe_load((ROOT / "isaac/stacks.yaml").read_text())["isaac"]
    if stack == "ppo":
        return "ppo", None
    route, _, cid = stack.partition(":")
    for c in reg.get(route, {}).get("checkpoints", []):
        if c["id"] == cid:
            return route, c
    raise SystemExit(f"unknown stack '{stack}'. Known: ppo, " + ", ".join(
        f"{r}:{c['id']}" for r in ("route_a", "route_c") for c in reg[r]["checkpoints"]))


def smoke():
    from isaaclab.app import AppLauncher
    sap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(sap)
    app = AppLauncher(sap.parse_args(rest)).app
    import gymnasium as gym
    import torch
    import onehand_isaac  # noqa: F401
    from onehand_isaac import sensors
    from onehand_isaac.pick_place_post_env import PickPlacePostEnvCfg
    cfg = PickPlacePostEnvCfg()
    cfg.cameras = True
    cfg.scene.num_envs = known.num_envs
    env = gym.make("OneHand-Franka-PickPlacePost-v0", cfg=cfg)
    obs, _ = env.reset()
    for _ in range(known.steps):
        obs, *_ = env.step(torch.zeros(known.num_envs, 8, device=env.unwrapped.device))
    rgb, depth, det = obs["stereo_rgb_l"], obs["stereo_depth"], obs["radar_valid"]
    report = {"stereo_rgb_l": list(rgb.shape), "rgb_mean_l": float(rgb.float().mean()),
              "rgb_mean_r": float(obs["stereo_rgb_r"].float().mean()),
              "stereo_valid_fraction": float(torch.isfinite(depth).float().mean()),
              "radar_cells": list(det.shape), "radar_detections_per_env": float(det.float().sum(-1).mean()),
              "radar_sees_arm": sensors.RADAR_SEES_ARM}
    print("SMOKE", json.dumps(report))
    env.close()
    app.close()


if MODE == "smoke":
    smoke()
elif known.stack == "ppo":
    sys.argv = [str(ROOT / "isaac/scripts/run.py"), MODE, "--num_envs", str(known.num_envs if MODE == "train" else known.episodes),
                "--seed", str(known.seed), *(["--checkpoint", known.checkpoint] if known.checkpoint else []), *rest]
    runpy.run_path(str(ROOT / "isaac/scripts/run.py"), run_name="__main__")
else:
    if MODE == "train":
        raise SystemExit("Route A and C checkpoints are frozen: nothing to train (protocol.yaml: no_training_rule).")
    route, entry = stack_entry(known.stack)
    from onehand_isaac.adapters import get_adapter
    adapter = get_adapter(entry["id"], entry.get("needs", ""))
    adapter.load(known.checkpoint or str(ROOT / "checkpoints" / entry["id"]), "cuda:0")   # raises until written
    raise SystemExit("adapter loaded; wiring it into onehand_isaac.scoring.score_policy is the next step")
