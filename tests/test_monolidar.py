"""Mono camera + base lidar sensing (xbody/classical/sensing_monolidar.py). Needs the Menagerie models in assets/.

Run: MUJOCO_GL=osmesa pytest tests/test_monolidar.py   (Torch: ./run.sh probe runs the same checks as a script)
"""
import functools
import os
import pathlib
import sys

import mujoco
import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "osmesa" if sys.platform.startswith("linux") else "glfw")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xbody.bodies import SPECS, robot_body_ids  # noqa: E402
from xbody.classical import pipeline  # noqa: E402
from xbody.classical.sensing_monolidar import MonoLidar, load_config  # noqa: E402
from xbody.scene import CLASSICAL, build_task, sample_layout  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "assets/mujoco_menagerie").exists(), reason="Menagerie models not installed")
CFG = load_config()


@functools.lru_cache(maxsize=None)
def model(body):
    return build_task(body)


def sense(body, ep):
    spec = SPECS[body]
    m = model(body)
    xy = sample_layout(np.random.default_rng(20261028 + ep), body, region_y=(-0.08, 0.06))
    d = mujoco.MjData(m)
    qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in spec["arm"]])
    d.qpos[qadr] = spec["home"]
    cq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
    d.qpos[cq:cq + 3] = [xy[0], xy[1], 0.015]
    mujoco.mj_forward(m, d)
    ml = MonoLidar(m, d, m, robot_body_ids(m, spec), body, qadr, CFG, seed=ep)
    r = mujoco.Renderer(m, ml.H, ml.W)
    look = CFG["camera"]["look_q"][body]
    cube, obs, _, info = ml.perceive(r, None if look is None else np.array(look))
    r.close()
    return xy, cube, obs, info, spec


@pytest.mark.parametrize("body", ["franka", "so101"])
def test_cube_from_one_monocular_image(body):
    xy, cube, _, _, _ = sense(body, 0)
    assert cube is not None, "the wrist camera did not see the cube from the look pose"
    assert np.linalg.norm(cube[:2] - xy) < 0.015


@pytest.mark.parametrize("body", ["franka", "so101"])
def test_lidar_finds_the_post_and_the_arm(body):
    _, _, obs, info, spec = sense(body, 1)
    off = np.array(spec["layout_offset"])
    post = np.array(CLASSICAL["post_xy"]) + off
    assert (np.linalg.norm(obs[:, :2] - post, axis=1) < 0.04).sum() >= 10
    assert info["n_arm"] > 500                                   # the arm itself is in the scan and is filtered out
    assert info["self_rms_mm"] < 1000 * 2 * CFG["lidar"]["range_noise_std_m"]   # belief model agrees up to range noise


def test_monolidar_never_calls_the_depth_perceiver(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the depth-camera Perceiver was used")
    monkeypatch.setattr(pipeline, "Perceiver", boom)
    e = pipeline.Episode("so101", {"input": "monolidar"}, 20261028, _stages())
    e.reset(sample_layout(np.random.default_rng(20261028), "so101", region_y=(-0.08, 0.06)))
    assert e.perceive() is True
    assert e.metrics["lidar_arm_returns"] > 500


def test_tsdf_is_not_applicable_without_depth():
    e = pipeline.Episode("so101", {"input": "monolidar", "world": "tsdf"}, 20261028, _stages())
    e.reset(sample_layout(np.random.default_rng(20261028), "so101", region_y=(-0.08, 0.06)))
    assert e.perceive() is False and "depth" in e.metrics["not_applicable"]


def _stages():
    import yaml
    return yaml.safe_load((ROOT / "protocol.yaml").read_text())["stages"]
