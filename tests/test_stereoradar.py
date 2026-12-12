"""Gripper stereo + forearm radar sensing (xbody/classical/sensing_stereoradar.py). Needs the Menagerie models in assets/.

Run: MUJOCO_GL=osmesa pytest tests/test_stereoradar.py   (Torch: ./run.sh probe runs the same checks as a script)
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
from xbody.classical.sensing_stereoradar import StereoRadar, load_config, radar_frame  # noqa: E402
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
    sr = StereoRadar(m, d, m, robot_body_ids(m, spec), body, qadr, CFG, seed=ep)
    cube, obs, oct_frames, tsdf_frames, info = sr.perceive(np.array(CFG["stereo"]["look_q"][body]))
    return xy, cube, obs, info, spec, m, d


@pytest.mark.parametrize("body", ["franka", "so101"])
def test_stereo_pair_is_rectified_on_the_gripper(body):
    m = model(body)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    cl, cr = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("stereo_l", "stereo_r"))
    assert m.cam_bodyid[cl] == m.cam_bodyid[cr]
    assert np.allclose(d.cam_xmat[cl], d.cam_xmat[cr])                      # parallel optical axes
    base = d.cam_xpos[cr] - d.cam_xpos[cl]
    assert np.isclose(np.linalg.norm(base), CFG["stereo"]["baseline_m"][body])
    assert np.isclose(base @ d.cam_xmat[cl].reshape(3, 3)[:, 0], np.linalg.norm(base))   # along image x


@pytest.mark.parametrize("body", ["franka", "so101"])
def test_cube_from_stereo_disparity(body):
    xy, cube, _, info, *_ = sense(body, 0)
    assert cube is not None, "the stereo pair did not see the cube from the look pose"
    assert np.linalg.norm(cube[:2] - xy) < 0.01
    assert abs(info["cube_z_est"] - 0.015) < 0.02                             # depth from disparity, no plane prior


@pytest.mark.parametrize("body", ["franka", "so101"])
def test_radar_is_on_the_forearm_and_finds_the_post_and_the_arm(body):
    _, _, obs, info, spec, m, d = sense(body, 1)
    _, _, bid = radar_frame(m, d, CFG["radar"]["mount"][body])
    assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) == CFG["radar"]["mount"][body]["body"]
    post = np.array(CLASSICAL["post_xy"]) + np.array(spec["layout_offset"])
    assert (np.linalg.norm(obs[:, :2] - post, axis=1) < 0.04).sum() >= 10
    assert info["n_arm"] > 50                                    # the gripper is in front of the radar, filtered out
    assert info["self_rms_mm"] < 30                             # belief model agrees up to range noise + coarse angle


def test_stereoradar_never_calls_the_depth_perceiver(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the exact-depth Perceiver was used")
    monkeypatch.setattr(pipeline, "Perceiver", boom)
    e = pipeline.Episode("so101", {"input": "stereoradar"}, 20261028, _stages())
    e.reset(sample_layout(np.random.default_rng(20261028), "so101", region_y=(-0.08, 0.06)))
    assert e.perceive() is True
    assert e.metrics["radar_arm_detections"] > 50 and e.metrics["stereo_cube_err_mm"] < 10


def test_tsdf_fuses_the_stereo_depth_map():
    e = pipeline.Episode("so101", {"input": "stereoradar", "world": "tsdf"}, 20261028, _stages())
    e.reset(sample_layout(np.random.default_rng(20261028), "so101", region_y=(-0.08, 0.06)))
    assert e.perceive() is True and not e.metrics.get("not_applicable")
    assert e.wm.occ.any()                                       # the stereo depth map produced occupied voxels


def _stages():
    import yaml
    return yaml.safe_load((ROOT / "protocol.yaml").read_text())["stages"]
