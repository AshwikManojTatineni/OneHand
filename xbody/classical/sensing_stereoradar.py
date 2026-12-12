"""Sensing for the hpc-stereo-adar branch: one stereo pair on top of the gripper plus one mmWave radar on the forearm.

This replaces the point-cloud input of decision-tree layer 1 (xbody/classical/perception.py) with exactly two
sensors, configured in config/sensing_stereoradar.yaml:

  stereo  Two rectified RGB cameras ("stereo_l", "stereo_r", xbody/scene.py). The cube is the red blob in both
          images; its centroids give a disparity and so a 3-D point, with no table-plane assumption. A depth map
          for the left camera follows the stereo error model: depth = f * baseline / disparity, with sub-pixel
          disparity noise (depth error grows with distance squared), a minimum resolvable disparity and random
          holes. Pixels that match the belief arm rendered from the same camera are the arm and are removed.
  radar   An FMCW mmWave radar (ADAR-class phased array) on the forearm. Rays are cast over its field of view
          and merged per resolution cell (azimuth x elevation x range): one detection per occupied cell, at the
          cell's mean range and mean direction, plus range and angle noise, reported with a detection
          probability, over a few frames. Each detection is classified by ray-casting its direction in the belief
          model: a hit on a belief robot link at the measured range is the arm itself (self-scan); everything
          else, minus the floor and the cube, is the obstacle map.

The simulator is the "real" arm (it may carry calibration errors); the belief model is what the pipeline plans
with. Sensors observe the real arm; sensor poses for back-projection and the self-filters use the belief arm.
"""
import pathlib

import mujoco
import numpy as np
import yaml

from scipy.spatial import cKDTree

from xbody.bodies import SPECS
from xbody.classical.perception import obstacle_points, red_mask
from xbody.classical.worldmodel import RobotPoints

CONFIG = pathlib.Path(__file__).resolve().parents[2] / "config/sensing_stereoradar.yaml"
CUBE_Z = 0.015


def load_config(path=CONFIG):
    return yaml.safe_load(pathlib.Path(path).read_text())


def radar_rays(cfg):
    """Sub-ray directions in the radar frame (x boresight, y left, z up) and each ray's (azimuth, elevation) cell."""
    R = cfg["radar"]
    s = R["subray_step_deg"]
    az = np.arange(R["fov_az_deg"][0] + s / 2, R["fov_az_deg"][1], s)
    el = np.arange(R["fov_el_deg"][0] + s / 2, R["fov_el_deg"][1], s)
    aa, ee = np.meshgrid(az, el)
    a, e = np.radians(aa.ravel()), np.radians(ee.ravel())
    dirs = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    cell = np.stack([((aa.ravel() - R["fov_az_deg"][0]) // R["az_res_deg"]),
                     ((ee.ravel() - R["fov_el_deg"][0]) // R["el_res_deg"])], -1).astype(int)
    return dirs, cell


def radar_frame(model, data, mount):
    """World position and rotation (columns: boresight, left, up) of the radar on its forearm body."""
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mount["body"])
    Rb = data.xmat[b].reshape(3, 3)
    fwd = Rb @ np.asarray(mount["boresight"], float); fwd /= np.linalg.norm(fwd)
    up = Rb @ np.asarray(mount["up"], float); up -= fwd * (up @ fwd); up /= np.linalg.norm(up)
    return data.xpos[b] + Rb @ np.asarray(mount["pos"], float), np.c_[fwd, np.cross(up, fwd), up], b


class StereoRadar:
    def __init__(self, model, data, belief_model, robot_body_ids, body, arm_qadr, cfg=None, seed=0):
        self.cfg = cfg or load_config()
        self.m, self.d = model, data
        self.mb = belief_model
        self.db = mujoco.MjData(belief_model)
        self.body = body
        self.qadr = np.asarray(arm_qadr)
        self.rng = np.random.default_rng(seed)
        self.rays, self.cell = radar_rays(self.cfg)
        self.mount = self.cfg["radar"]["mount"][body]
        self.robot_geoms = np.where(np.isin(model.geom_bodyid, list(robot_body_ids)))[0]
        self.robot_geom_mask = np.zeros(model.ngeom + 1, bool)
        self.robot_geom_mask[self.robot_geoms] = True
        self.robot_pts = RobotPoints(belief_model, set(robot_body_ids), per_geom=200, seed=seed)
        off = np.r_[SPECS[body]['layout_offset'], 0]
        # the pipeline's workspace box (pipeline.Episode.perceive bounds): points outside it are not obstacles
        self.box = (np.array([off[0] - 0.05, -0.25, 0.0]), np.array([off[0] + 0.45, 0.40, 0.35]))
        S = self.cfg["stereo"]
        self.H, self.W = S["height"], S["width"]
        self.B = S["baseline_m"][body]
        self.cams = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("stereo_l", "stereo_r")}
        self.cams_b = {n: mujoco.mj_name2id(belief_model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in self.cams}
        if min(self.cams.values()) < 0:
            raise ValueError("model has no stereo_l/stereo_r cameras (xbody/scene.py add_stereo_pair)")
        self.f = 0.5 * self.H / np.tan(np.radians(belief_model.cam_fovy[self.cams_b["stereo_l"]]) / 2)
        jid = mujoco.mj_name2id(belief_model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.cube_qadr = int(belief_model.jnt_qposadr[jid]) if jid >= 0 else None
        self.last = {}

    # ------------------------------------------------------------------ belief kinematics
    def _sync_belief(self):
        """Belief arm at the joint angles the encoders report (taken from the real arm), cube out of the way."""
        db = self.db
        db.qpos[:] = self.mb.qpos0
        db.qpos[self.qadr] = self.d.qpos[self.qadr]
        if self.cube_qadr is not None:
            db.qpos[self.cube_qadr:self.cube_qadr + 3] = [5.0, 5.0, CUBE_Z]   # the belief model knows no cube
        mujoco.mj_forward(self.mb, db)

    # ------------------------------------------------------------------ radar
    def radar_scan(self):
        """Radar detections in the world frame, split into obstacles and the arm self-scan.

        Returns (origin, scene_pts, arm_pts, info). info carries counts and the self-model check: RMS of (measured
        range - belief range) over detections the belief model puts on the arm.
        """
        R = self.cfg["radar"]
        origin, Rr, bid = radar_frame(self.m, self.d, self.mount)
        dirs_w = self.rays @ Rr.T
        n = len(dirs_w)
        dets_dir, dets_r = [], []
        for _ in range(R["frames"]):
            gid = np.zeros(n, np.int32); dist = np.zeros(n)
            # the carrier link is excluded: the antenna sits on its surface and does not see through it
            mujoco.mj_multiRay(self.m, self.d, origin, dirs_w.ravel(), None, 1, bid, gid, dist, None, n, R["range_max_m"])
            ok = (gid >= 0) & (dist > R["range_min_m"])
            if not ok.any():
                continue
            rbin = (dist[ok] // R["range_res_m"]).astype(int)
            key = self.cell[ok, 0] * 10 ** 6 + self.cell[ok, 1] * 10 ** 4 + rbin
            uk, inv = np.unique(key, return_inverse=True)
            cnt = np.bincount(inv)
            r_mean = np.bincount(inv, dist[ok]) / cnt
            d_mean = np.stack([np.bincount(inv, dirs_w[ok][:, k]) for k in range(3)], -1)
            d_mean /= np.linalg.norm(d_mean, axis=1, keepdims=True)
            keep = self.rng.random(len(uk)) < R["detection_prob"]
            r_meas = r_mean[keep] + self.rng.normal(0, R["range_noise_std_m"], keep.sum())
            dd = d_mean[keep] + np.radians(R["angle_noise_std_deg"]) * self.rng.normal(size=(keep.sum(), 3))
            dd /= np.linalg.norm(dd, axis=1, keepdims=True)
            dets_dir.append(dd); dets_r.append(r_meas)
        if not dets_dir:
            e = np.zeros((0, 3))
            return origin, e, e, dict(n_det=0, n_arm=0, self_rms_mm=float("nan"))
        D, r = np.concatenate(dets_dir), np.concatenate(dets_r)

        # Same directions through the belief model, from the belief radar pose: which detections are the arm?
        self._sync_belief()
        origin_b, _, bid_b = radar_frame(self.mb, self.db, self.mount)
        k = len(D)
        gid_b = np.zeros(k, np.int32); dist_b = np.zeros(k)
        mujoco.mj_multiRay(self.mb, self.db, origin_b, D.ravel(), None, 1, bid_b, gid_b, dist_b, None, k, R["range_max_m"])
        on_arm = (gid_b >= 0) & self.robot_geom_mask[np.maximum(gid_b, 0)]
        ray_hit = on_arm & (np.abs(r - dist_b) < R["self_filter_tol_m"])
        resid = (r - dist_b)[ray_hit]
        pts = origin_b + D * r[:, None]
        # Radar angles are coarse: a detection off the edge of a thin link has a belief ray that misses the link.
        # So a detection is also the arm when it lies within the tolerance of the belief arm's surface.
        near = cKDTree(self.robot_pts.world(self.db.qpos)).query(pts)[0] < R["self_filter_tol_m"]
        self_hit = ray_hit | near
        info = dict(n_det=int(k), n_arm=int(self_hit.sum()),
                    self_rms_mm=float(1000 * np.sqrt(np.mean(resid ** 2))) if len(resid) else float("nan"))
        return origin_b, pts[~self_hit], pts[self_hit], info

    # ------------------------------------------------------------------ stereo
    def _render(self, renderer, data, cam, depth=False, seg=False):
        renderer.disable_depth_rendering(); renderer.disable_segmentation_rendering()
        if depth:
            renderer.enable_depth_rendering()
        if seg:
            renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=cam)
        out = renderer.render().copy()
        renderer.disable_depth_rendering(); renderer.disable_segmentation_rendering()
        return out[..., 0] if seg else out

    def _blob(self, rgb):
        mask = red_mask(rgb.reshape(-1, 3).astype(float) / 255).reshape(rgb.shape[:2])
        if mask.sum() < 4:
            return None, mask
        v, u = np.nonzero(mask)
        c = np.array([u.mean(), v.mean()])
        s = self.cfg["stereo"]["centroid_noise_px"]
        return (c + self.rng.normal(0, s, 2) if s else c), mask

    def _cam_to_world(self, uv, z):
        """Left-camera pixels (u, v) at depth z -> world points, with the belief camera pose."""
        x = (uv[:, 0] - self.W / 2 + 0.5) / self.f * z
        y = -(uv[:, 1] - self.H / 2 + 0.5) / self.f * z
        pc = np.stack([x, y, -z], -1)                              # MuJoCo cameras look along -z
        c = self.cams_b["stereo_l"]
        return pc @ self.db.cam_xmat[c].reshape(3, 3).T + self.db.cam_xpos[c]

    def stereo(self, rend, rend_b):
        """(cube xyz or None, depth map with the arm removed, scene points, red flags, camera tuple, info)."""
        S = self.cfg["stereo"]
        rgb_l = self._render(rend, self.d, self.cams["stereo_l"])
        rgb_r = self._render(rend, self.d, self.cams["stereo_r"])
        z_true = self._render(rend, self.d, self.cams["stereo_l"], depth=True)
        self._sync_belief()
        info = {}

        # cube: blob centroids in both images -> disparity -> 3-D point
        cl, mask = self._blob(rgb_l)
        cr, _ = self._blob(rgb_r)
        cube = None
        if cl is not None and cr is not None:
            disp = cl[0] - cr[0]
            info["cube_disparity_px"] = float(disp)
            if disp > S["min_disparity_px"]:
                p = self._cam_to_world(cl[None], np.array([self.f * self.B / disp]))[0]
                info["cube_z_est"] = float(p[2])
                cube = np.array([p[0], p[1], CUBE_Z])                # the cube rests on the table

        # depth map from the stereo error model (the matcher itself is not simulated)
        valid = np.isfinite(z_true) & (z_true > 0.02)
        disp = np.where(valid, self.f * self.B / np.maximum(z_true, 1e-6), 0.0)
        disp = disp + self.rng.normal(0, S["disparity_noise_px"], disp.shape)
        valid &= (disp > S["min_disparity_px"]) & (self.rng.random(disp.shape) > S["invalid_fraction"])
        z = np.where(valid, self.f * self.B / np.maximum(disp, 1e-6), np.inf)
        valid &= z < S["max_depth_m"]
        z = np.where(valid, z, np.inf)

        # self-filter: the belief arm rendered from the belief camera; matching pixels are the arm
        zb = self._render(rend_b, self.db, self.cams_b["stereo_l"], depth=True)
        sb = self._render(rend_b, self.db, self.cams_b["stereo_l"], seg=True)
        arm = np.isin(sb, self.robot_geoms) & (np.abs(z - zb) < S["self_filter_tol_m"] + 0.02 * zb)
        info["stereo_arm_px"] = int((arm & valid).sum())
        z_scene = np.where(arm, np.inf, z)
        v, u = np.nonzero(np.isfinite(z_scene))
        P = self._cam_to_world(np.stack([u, v], -1).astype(float), z_scene[v, u])
        red = red_mask(rgb_l[v, u].astype(float) / 255)
        c = self.cams_b["stereo_l"]
        cam = (self.db.cam_xmat[c].reshape(3, 3).copy(), self.db.cam_xpos[c].copy(), self.f, self.H, self.W)
        info["stereo_valid_fraction"] = float(valid.mean())
        self.last.update(rgb_l=rgb_l, depth=z_scene)
        return cube, z_scene, P, red, cam, info

    # ------------------------------------------------------------------ one perception step
    def perceive(self, q_look=None):
        """(cube xyz or None, obstacle points, octomap frames, tsdf frames, info).

        q_look: arm pose for the look (config look_q); the arm is put there for the measurement and restored
        afterwards. The move itself is not simulated and not charged to the episode.
        octomap frames: [(name, None, None, None, points, origin)] for the radar and the stereo camera.
        tsdf frames: the stereo depth map only (radar detections are not a depth image).
        """
        saved = self.d.qpos[self.qadr].copy()
        if q_look is not None:
            self.d.qpos[self.qadr] = q_look
            mujoco.mj_forward(self.m, self.d)
        rend = mujoco.Renderer(self.m, self.H, self.W)
        rend_b = mujoco.Renderer(self.mb, self.H, self.W)
        try:
            r_origin, r_scene, r_arm, info = self.radar_scan()
            cube, depth, P, red, cam, sinfo = self.stereo(rend, rend_b)
        finally:
            rend.close(); rend_b.close()
            if q_look is not None:
                self.d.qpos[self.qadr] = saved
                mujoco.mj_forward(self.m, self.d)
        info.update(sinfo)
        info["cube_seen"] = cube is not None
        floor_z = self.cfg["radar"]["obstacle_floor_z_m"]
        # stereo points: dense, clustered like any depth cloud; radar detections: sparse (cells several cm apart),
        # so only the floor and the cube's neighbourhood are removed, without clustering
        s_obs = obstacle_points(P, red, cube, floor_z=floor_z) if len(P) else P
        if len(s_obs):
            s_obs = s_obs[np.all((s_obs >= self.box[0]) & (s_obs <= self.box[1]), 1)]
        # floor cut grows with range: angle noise moves a floor return up by about range * angle error
        lift = 3 * np.radians(self.cfg["radar"]["angle_noise_std_deg"]) * np.linalg.norm(r_scene - r_origin, axis=1)
        r_obs = r_scene[(r_scene[:, 2] > floor_z + lift) & np.all((r_scene >= self.box[0]) & (r_scene <= self.box[1]), 1)]
        if cube is not None and len(r_obs):
            r_obs = r_obs[np.linalg.norm(r_obs[:, :2] - cube[:2], axis=1) > 0.04]
        info["radar_obstacle_pts"] = int(len(r_obs))
        info["stereo_obstacle_pts"] = int(len(s_obs))
        obs = np.concatenate([r_obs, s_obs]) if len(s_obs) else r_obs
        oct_frames = [("radar", None, None, None, r_obs, r_origin)]
        if len(s_obs):
            oct_frames.append(("stereo", None, None, None, s_obs, cam[1]))
        tsdf_frames = [("stereo_l", self.last["rgb_l"], depth, None, P, cam)]
        return cube, obs, oct_frames, tsdf_frames, info
