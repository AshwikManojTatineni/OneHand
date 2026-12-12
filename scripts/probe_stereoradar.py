"""Probe the stereo + radar sensing on both bodies: does the stereo pair see the cube from the look pose, how far
off is the stereo cube estimate, what does the forearm radar see of the arm and of the post, and how big is the
self-model residual.

Usage: python scripts/probe_stereoradar.py [franka|so101 ...] [--n N]
"""
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa" if sys.platform.startswith("linux") else "glfw")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xbody.bodies import SPECS, robot_body_ids  # noqa: E402
from xbody.classical.sensing_stereoradar import StereoRadar, load_config  # noqa: E402
from xbody.scene import CLASSICAL, build_task, sample_layout  # noqa: E402


def probe(body, n, cfg=None, m=None, quiet=False):
    spec = SPECS[body]
    m = m or build_task(body)
    rb = robot_body_ids(m, spec)
    cfg = cfg or load_config()
    rows = []
    for ep in range(n):
        rng = np.random.default_rng(20261028 + ep)
        cube_xy = sample_layout(rng, body, region_y=(-0.08, 0.06))
        d = mujoco.MjData(m)
        qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in spec["arm"]])
        d.qpos[qadr] = spec["home"]
        cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
        d.qpos[cq:cq + 3] = [cube_xy[0], cube_xy[1], 0.015]
        d.qpos[cq + 3:cq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        s = StereoRadar(m, d, m, rb, body, qadr, cfg, seed=ep)
        cube, obs, _, _, info = s.perceive(q_look=np.array(cfg["stereo"]["look_q"][body]))
        err = None if cube is None else 1000 * float(np.linalg.norm(cube[:2] - cube_xy))
        off = np.r_[spec["layout_offset"], 0]
        post = np.array(CLASSICAL["post_xy"]) + off[:2]
        near = lambda P: int((np.linalg.norm(P[:, :2] - post, axis=1) < 0.04).sum()) if len(P) else 0  # noqa: E731
        rows.append(dict(seen=cube is not None, err_mm=err, obs=len(obs), post_pts=near(obs), **info))
        if not quiet:
            print(body, ep, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    seen = [r["err_mm"] for r in rows if r["seen"]]
    summary = dict(body=body, seen=len(seen), n=n, err_mean=float(np.mean(seen)) if seen else float("nan"),
                   err_max=float(np.max(seen)) if seen else float("nan"),
                   radar_det=float(np.mean([r["n_det"] for r in rows])),
                   radar_arm=float(np.mean([r["n_arm"] for r in rows])),
                   radar_post=float(np.mean([r["radar_obstacle_pts"] for r in rows])),
                   post_pts=float(np.mean([r["post_pts"] for r in rows])),
                   self_rms=float(np.nanmean([r["self_rms_mm"] for r in rows])))
    print(f"== {body}: cube seen {len(seen)}/{n}, stereo error mean {summary['err_mean']:.1f} mm, max "
          f"{summary['err_max']:.1f} mm; radar detections {summary['radar_det']:.0f} (arm {summary['radar_arm']:.0f}, "
          f"obstacle {summary['radar_post']:.0f}); post points {summary['post_pts']:.0f}; radar self rms "
          f"{summary['self_rms']:.1f} mm", flush=True)
    return summary, rows


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 5
    for b in [a for a in args if a in SPECS] or list(SPECS):
        probe(b, n)
