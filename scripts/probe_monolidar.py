"""Probe the mono + lidar sensing on both bodies: is the cube visible from the home pose, how far off is the mono
cube estimate, what does the lidar see of the arm and of the post, and how big is the self-model residual.

Usage: python scripts/probe_monolidar.py [franka|so101 ...] [--n N]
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
from xbody.classical.sensing_monolidar import MonoLidar, load_config  # noqa: E402
from xbody.scene import CLASSICAL, build_task, sample_layout  # noqa: E402


def probe(body, n):
    spec = SPECS[body]
    m = build_task(body)
    rb = robot_body_ids(m, spec)
    cfg = load_config()
    rows = []
    for ep in range(n):
        rng = np.random.default_rng(20261028 + ep)
        cube_xy = sample_layout(rng, body, region_y=(-0.08, 0.06))
        d = mujoco.MjData(m)
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in spec["arm"]]
        qadr = np.array([m.jnt_qposadr[j] for j in jids])
        d.qpos[qadr] = spec["home"]
        cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
        d.qpos[cq:cq + 3] = [cube_xy[0], cube_xy[1], 0.015]
        d.qpos[cq + 3:cq + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        s = MonoLidar(m, d, m, rb, body, qadr, cfg, seed=ep)
        r = mujoco.Renderer(m, s.H, s.W)
        look = cfg["camera"]["look_q"][body]
        cube, obs, _, info = s.perceive(r, q_look=look)
        r.close()
        err = None if cube is None else 1000 * float(np.linalg.norm(cube[:2] - cube_xy))
        off = np.r_[spec["layout_offset"], 0]
        ox, oy = CLASSICAL["post_xy"]
        post = np.array([ox, oy]) + off[:2]
        post_pts = int((np.linalg.norm(obs[:, :2] - post, axis=1) < 0.04).sum()) if len(obs) else 0
        rows.append(dict(seen=cube is not None, err_mm=err, obs=len(obs), post_pts=post_pts, **info))
        print(body, ep, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    seen = [r["err_mm"] for r in rows if r["seen"]]
    print(f"== {body}: cube seen {len(seen)}/{n}, mono error mean {np.mean(seen) if seen else float('nan'):.1f} mm, "
          f"max {np.max(seen) if seen else float('nan'):.1f} mm; post points mean {np.mean([r['post_pts'] for r in rows]):.0f}; "
          f"arm returns mean {np.mean([r['n_arm'] for r in rows]):.0f}; self rms {np.nanmean([r['self_rms_mm'] for r in rows]):.2f} mm")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 5
    for b in [a for a in args if a in SPECS] or list(SPECS):
        probe(b, n)
