"""Sensing for the hpc-mono-lidar branch: one monocular gripper camera plus one lidar on a mast behind the base.

This replaces the point-cloud input of decision-tree layer 1 (xbody/classical/perception.py) with exactly two
sensors, configured in config/sensing_monolidar.yaml:

  mono   The wrist camera gives a bearing and nothing else. The cube is found as the red blob; its pixel
         centroid is turned into a ray with the camera pose from the robot's belief model, and the ray is
         intersected with the table plane. No depth is read, so there is nothing to back-project.
  lidar  A spinning 3-D lidar scans the room and the arm. Each return is classified by ray-casting the same ray
         in the belief model: a return on a belief robot link at the measured range is the arm itself. Those
         returns are the arm self-scan (their residual against the belief model is reported as a self-model
         check); everything else, minus the cube, is the obstacle map.

The simulator is the "real" arm (it may carry calibration errors); the belief model is what the pipeline plans
with. Sensors observe the real arm; kinematics for the camera pose and the self-filter use the belief arm.
"""
import pathlib

import mujoco
import numpy as np
import yaml

from xbody.classical.perception import obstacle_points, red_mask

CONFIG = pathlib.Path(__file__).resolve().parents[2] / "config/sensing_monolidar.yaml"


def load_config(path=CONFIG):
    return yaml.safe_load(pathlib.Path(path).read_text())


def lidar_directions(cfg):
    """Unit ray directions in the mast frame (z up): full turn in azimuth, elevation band from the config."""
    L = cfg["lidar"]
    az = np.deg2rad(np.arange(0.0, 360.0, L["azimuth_step_deg"]))
    lo, hi = L["elevation_deg"]
    el = np.deg2rad(np.arange(lo, hi + 1e-9, L["elevation_step_deg"]))
    aa, ee = np.meshgrid(az, el)
    return np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], -1).reshape(-1, 3)


class MonoLidar:
    def __init__(self, model, data, belief_model, robot_body_ids, body, arm_qadr, cfg=None, seed=0):
        self.cfg = cfg or load_config()
        self.m, self.d = model, data
        self.mb = belief_model
        self.db = mujoco.MjData(belief_model)
        self.body = body
        self.qadr = np.asarray(arm_qadr)
        self.rng = np.random.default_rng(seed)
        self.dirs = lidar_directions(self.cfg)
        self.robot_geoms = set(np.where(np.isin(model.geom_bodyid, list(robot_body_ids)))[0])
        self.robot_geom_mask = np.zeros(model.ngeom + 1, bool)
        self.robot_geom_mask[list(self.robot_geoms)] = True
        root = [b for b in robot_body_ids if model.body_parentid[b] == 0][0]
        self.root = root
        cam = self.cfg["camera"]
        self.H, self.W = cam["height"], cam["width"]
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam["name"])
        self.cam_id_b = mujoco.mj_name2id(belief_model, mujoco.mjtObj.mjOBJ_CAMERA, cam["name"])
        self.last = {}
        jid = mujoco.mj_name2id(belief_model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.cube_qadr = int(belief_model.jnt_qposadr[jid]) if jid >= 0 else None

    # ------------------------------------------------------------------ belief kinematics
    def _sync_belief(self):
        """Belief arm at the joint angles the encoders report (taken from the real arm), cube out of the way."""
        db = self.db
        db.qpos[:] = self.mb.qpos0
        db.qpos[self.qadr] = self.d.qpos[self.qadr]
        if self.cube_qadr is not None:
            db.qpos[self.cube_qadr:self.cube_qadr + 3] = [5.0, 5.0, 0.015]   # the belief model knows no cube
        mujoco.mj_forward(self.mb, db)

    # ------------------------------------------------------------------ lidar
    def scan(self):
        """Lidar returns in the world frame, split into the arm self-scan and the rest.

        Returns (origin, scene_pts, arm_pts, info). info carries the self-model check: RMS of (measured range -
        belief range) over the returns that the belief model says are on the arm, and the counts.
        """
        L = self.cfg["lidar"]
        m, d = self.m, self.d
        origin = d.xpos[self.root] + d.xmat[self.root].reshape(3, 3) @ np.array(L["mount_m"][self.body])
        vec = self.dirs.ravel()
        n = len(self.dirs)
        gid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        mujoco.mj_multiRay(m, d, origin, vec, None, 1, -1, gid, dist, None, n, L["range_max_m"])
        ok = (gid >= 0) & (dist > L["range_min_m"])
        if L["dropout_fraction"]:
            ok &= self.rng.random(n) > L["dropout_fraction"]
        r = dist + (self.rng.normal(0, L["range_noise_std_m"], n) if L["range_noise_std_m"] else 0.0)

        # Same rays through the belief model: which returns would be on the arm?
        self._sync_belief()
        origin_b = self.db.xpos[self.root] + self.db.xmat[self.root].reshape(3, 3) @ np.array(L["mount_m"][self.body])
        gid_b = np.zeros(n, np.int32)
        dist_b = np.zeros(n)
        mujoco.mj_multiRay(self.mb, self.db, origin_b, vec, None, 1, -1, gid_b, dist_b, None, n, L["range_max_m"])
        belief_on_arm = (gid_b >= 0) & self.robot_geom_mask[np.maximum(gid_b, 0)]
        self_hit = ok & belief_on_arm & (np.abs(r - dist_b) < L["self_filter_tol_m"])

        pts = origin + self.dirs * r[:, None]
        resid = (r - dist_b)[ok & belief_on_arm & (np.abs(r - dist_b) < 0.10)]
        info = dict(n_rays=int(n), n_returns=int(ok.sum()), n_arm=int(self_hit.sum()),
                    self_rms_mm=float(1000 * np.sqrt(np.mean(resid ** 2))) if len(resid) else float("nan"))
        self.last["origin"] = origin
        return origin, pts[ok & ~self_hit], pts[self_hit], info

    # ------------------------------------------------------------------ mono
    def cube_from_camera(self, renderer, plane_z=None):
        """Cube position from the wrist image only: red-blob centroid -> ray -> table plane. None if not seen."""
        cam = self.cfg["camera"]
        plane_z = cam["cube_plane_z"] if plane_z is None else plane_z
        renderer.update_scene(self.d, camera=self.cam_id)
        rgb = renderer.render()
        mask = red_mask(rgb.reshape(-1, 3).astype(float) / 255).reshape(rgb.shape[:2])
        if mask.sum() < 4:
            return None
        v, u = np.nonzero(mask)
        uc, vc = u.mean(), v.mean()
        if cam["centroid_noise_px"]:
            uc += self.rng.normal(0, cam["centroid_noise_px"])
            vc += self.rng.normal(0, cam["centroid_noise_px"])
        f = 0.5 * self.H / np.tan(np.radians(self.mb.cam_fovy[self.cam_id_b]) / 2)
        ray_c = np.array([(uc - self.W / 2 + 0.5) / f, -(vc - self.H / 2 + 0.5) / f, -1.0])   # MuJoCo: looks -z
        self._sync_belief()
        R = self.db.cam_xmat[self.cam_id_b].reshape(3, 3)
        o = self.db.cam_xpos[self.cam_id_b]
        ray = R @ ray_c
        if ray[2] >= -1e-6:
            return None                                   # looks at or above the horizon
        t = (plane_z - o[2]) / ray[2]
        p = o + t * ray
        self.last["blob_px"] = int(mask.sum())
        return np.array([p[0], p[1], 0.015])

    # ------------------------------------------------------------------ one perception step
    def perceive(self, renderer, q_look=None):
        """(cube xyz or None, obstacle points, (origin, points) for the octomap, info).

        q_look: arm pose for the look (config look_q); the arm is put there for the scan and restored afterwards.
        The move itself is not simulated and not charged to the episode.
        """
        saved = self.d.qpos[self.qadr].copy()
        if q_look is not None:
            self.d.qpos[self.qadr] = q_look
            mujoco.mj_forward(self.m, self.d)
        try:
            origin, scene, arm, info = self.scan()
            cube = self.cube_from_camera(renderer)
        finally:
            if q_look is not None:
                self.d.qpos[self.qadr] = saved
                mujoco.mj_forward(self.m, self.d)
        info["cube_seen"] = cube is not None
        floor_z = self.cfg["lidar"]["obstacle_floor_z_m"]
        obs = obstacle_points(scene, np.zeros(len(scene), bool), cube, floor_z=floor_z) if len(scene) else scene
        return cube, obs, (origin, scene[scene[:, 2] > floor_z]), info
