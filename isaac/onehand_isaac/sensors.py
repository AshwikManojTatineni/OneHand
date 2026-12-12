"""Isaac Lab sensors for the hpc-stereo-adar branch, built from config/sensing_stereoradar.yaml (the same file the
MuJoCo stack reads): one stereo RGB pair on top of the gripper and one mmWave radar on the forearm. Nothing else.

NOT YET RUN. Written against the Isaac Lab ray-caster and tiled-camera API; the first `./run.sh isaac smoke` is the
test and will probably need small API fixes. Design, mirroring xbody/classical/sensing_stereoradar.py:
  - Stereo: two TiledCameras on panda_hand, parallel axes, baseline along image x. Each gives RGB; the left one also
    gives depth to the image plane, which `stereo_depth` turns into stereo depth (f * B / noisy disparity, minimum
    disparity, holes), since the stereo matcher itself is not simulated (same model as MuJoCo).
  - Radar: a ray caster on panda_link4 (the forearm, which does not spin with joint 5) casting a 1-degree grid over
    the radar field of view; `radar_detections` merges rays per resolution cell and adds noise and dropouts.
    A plain RayCaster only hits static meshes (ground, post); seeing the arm (self-scan) needs Isaac Lab's
    multi-mesh ray caster with tracked transforms. `build_radar` uses it when available, else sets
    RADAR_SEES_ARM = False and the self-scan is absent.
"""
import math
import pathlib

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config/sensing_stereoradar.yaml").read_text())
RADAR_SEES_ARM = True


def _quat_wxyz(R):
    """Rotation matrix -> (w, x, y, z)."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


def stereo_offsets(body="franka"):
    """[(name, pos, quat_wxyz)] in the gripper frame, OpenGL camera convention (looks -z, y up), as in MuJoCo."""
    S = CONFIG["stereo"]
    mt = S["mount"][body]
    pos = np.array(mt["pos"], float)
    zc = -(np.array(mt["look_at"], float) - pos); zc /= np.linalg.norm(zc)
    xc = np.cross(mt.get("up", [0, 1.0, 0]), zc); xc /= np.linalg.norm(xc)
    R = np.c_[xc, np.cross(zc, xc), zc]
    half = 0.5 * S["baseline_m"][body] * xc
    q = _quat_wxyz(R)
    return [("stereo_l", tuple(pos - half), q), ("stereo_r", tuple(pos + half), q)]


def build_stereo_cameras(hand_prim, body="franka"):
    """Two TiledCameraCfg on the gripper. Left: RGB + depth (for the stereo error model); right: RGB."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg
    S = CONFIG["stereo"]
    # focal length from the vertical field of view: f_px = H / 2 / tan(fovy / 2); aperture keeps the pixel aspect
    fovy = math.radians(S["fovy_deg"][body])
    v_ap = 20.955 * S["height"] / S["width"]
    focal = v_ap / 2 / math.tan(fovy / 2)
    out = []
    for name, pos, q in stereo_offsets(body):
        out.append(TiledCameraCfg(
            prim_path=f"{hand_prim}/{name}",
            offset=TiledCameraCfg.OffsetCfg(pos=pos, rot=q, convention="opengl"),
            data_types=["rgb", "distance_to_image_plane"] if name == "stereo_l" else ["rgb"],
            width=S["width"], height=S["height"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955)))
    return out


def stereo_depth(z_true, body="franka", generator=None):
    """Stereo depth (envs, H, W) from the left camera's true depth: noisy disparity, minimum disparity, holes."""
    import torch
    S = CONFIG["stereo"]
    f = 0.5 * S["height"] / math.tan(math.radians(S["fovy_deg"][body]) / 2)
    fb = f * S["baseline_m"][body]
    z = z_true.squeeze(-1)
    disp = fb / z.clamp_min(1e-6) + S["disparity_noise_px"] * torch.randn(z.shape, device=z.device, generator=generator)
    ok = torch.isfinite(z) & (disp > S["min_disparity_px"]) & \
        (torch.rand(z.shape, device=z.device, generator=generator) > S["invalid_fraction"])
    d = fb / disp.clamp_min(1e-6)
    return torch.where(ok & (d < S["max_depth_m"]), d, torch.full_like(d, float("inf")))


def radar_pattern_args():
    R = CONFIG["radar"]
    lo, hi = R["fov_el_deg"]
    s = R["subray_step_deg"]
    return dict(channels=int(round((hi - lo) / s)), vertical_fov_range=(lo + s / 2, hi - s / 2),
                horizontal_fov_range=tuple(R["fov_az_deg"]), horizontal_res=s)


def radar_offset(body="franka"):
    """(pos, quat_wxyz) of the radar in its forearm link frame: x = boresight, z = up."""
    mt = CONFIG["radar"]["mount"][body]
    fwd = np.array(mt["boresight"], float); fwd /= np.linalg.norm(fwd)
    up = np.array(mt["up"], float); up -= fwd * (up @ fwd); up /= np.linalg.norm(up)
    return tuple(mt["pos"]), _quat_wxyz(np.c_[fwd, np.cross(up, fwd), up])


def build_radar(body, link_prim, targets=("/World/ground",)):
    """Ray-caster radar on the forearm link `link_prim` (Franka: panda_link4)."""
    global RADAR_SEES_ARM
    from isaaclab.sensors.ray_caster import patterns
    pat = patterns.LidarPatternCfg(**radar_pattern_args())
    pos, rot = radar_offset(body)
    robot = link_prim.rsplit("/", 1)[0]
    try:
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg as Cfg
        extra = dict(mesh_prim_paths=[Cfg.RaycastTargetCfg(prim_expr=p, track_mesh_transforms=True)
                                      for p in (*targets, robot + "/panda_(link[5-7]|hand|leftfinger|rightfinger)")])
    except ImportError:
        from isaaclab.sensors.ray_caster import RayCasterCfg as Cfg
        extra = dict(mesh_prim_paths=list(targets))
        RADAR_SEES_ARM = False
    return Cfg(prim_path=link_prim, offset=Cfg.OffsetCfg(pos=pos, rot=rot), attach_yaw_only=False, pattern_cfg=pat,
               debug_vis=False, max_distance=CONFIG["radar"]["range_max_m"], **extra)


def radar_detections(hits_w, origin_w, generator=None):
    """Merge ray hits into radar detections, per env: one per occupied (azimuth, elevation, range) cell.

    hits_w (envs, rays, 3), origin_w (envs, 3). Rays are ordered as LidarPatternCfg makes them (elevation-major).
    Returns (envs, cells, 3) detection points with NaN where a cell has no detection, plus a validity mask.
    Same model as xbody/classical/sensing_stereoradar.py: mean range and direction per cell, range and angle noise,
    detection probability. DIFFERENCE: here a beam cell keeps only its nearest range bin; the MuJoCo model keeps every
    occupied range bin. To be aligned once the smoke test shows the ray tensor layout.
    """
    import torch
    R = CONFIG["radar"]
    a = radar_pattern_args()
    n_el = a["channels"]
    n_az = hits_w.shape[1] // n_el
    s = R["subray_step_deg"]
    ka, ke = max(1, int(R["az_res_deg"] / s)), max(1, int(R["el_res_deg"] / s))
    v = hits_w - origin_w[:, None]
    r = v.norm(dim=-1)
    ok = torch.isfinite(r) & (r > R["range_min_m"]) & (r < R["range_max_m"])
    r = torch.where(ok, r, torch.full_like(r, float("inf"))).view(-1, n_el, n_az)
    u = torch.where(ok[..., None], v / r.view(v.shape[:2])[..., None].clamp_min(1e-6), torch.zeros_like(v))
    E, A = n_el // ke, n_az // ka
    r = r[:, :E * ke, :A * ka].reshape(-1, E, ke, A, ka).permute(0, 1, 3, 2, 4).reshape(-1, E, A, ke * ka)
    u = u.view(-1, n_el, n_az, 3)[:, :E * ke, :A * ka].reshape(-1, E, ke, A, ka, 3).permute(0, 1, 3, 2, 4, 5)
    u = u.reshape(-1, E, A, ke * ka, 3)
    rmin = r.min(-1).values                                          # nearest target in the beam
    same = (r - rmin[..., None]).abs() < R["range_res_m"]
    w = same.float()
    rng = (torch.where(same, r, torch.zeros_like(r)).sum(-1)) / w.sum(-1).clamp_min(1)
    dirn = (u * w[..., None]).sum(-2)
    dirn = dirn / dirn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    det = torch.isfinite(rmin) & (torch.rand(rmin.shape, device=r.device, generator=generator) < R["detection_prob"])
    rng = rng + R["range_noise_std_m"] * torch.randn(rng.shape, device=r.device, generator=generator)
    dirn = dirn + math.radians(R["angle_noise_std_deg"]) * torch.randn(dirn.shape, device=r.device, generator=generator)
    dirn = dirn / dirn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    pts = origin_w[:, None, None] + dirn * rng[..., None]
    pts = torch.where(det[..., None], pts, torch.full_like(pts, float("nan")))
    return pts.reshape(pts.shape[0], -1, 3), det.reshape(det.shape[0], -1)
