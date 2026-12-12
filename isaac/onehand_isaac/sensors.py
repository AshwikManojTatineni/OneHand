"""Isaac Lab sensors for the hpc-mono-lidar branch, built from config/sensing_monolidar.yaml (the same file the MuJoCo
stack reads): one monocular RGB camera on the gripper and one 3-D lidar on a mast beside the base. Nothing else.

NOT YET RUN. Written against Isaac Lab 2.3 (the version ncr_robot trains with); the first `./run.sh isaac smoke` is
the test and will probably need small API fixes. Known open points:
  - A plain RayCaster only hits static meshes (ground, post). Seeing the arm itself needs Isaac Lab's multi-mesh ray
    caster with tracked mesh transforms; `build_lidar` uses it when the installed Isaac Lab has it and otherwise falls
    back to the static one and sets `LIDAR_SEES_ARM = False`, so the self-scan is simply absent.
  - The wrist camera pose is copied from the MuJoCo Franka mount (hand-frame offset in pick_place_post_env.py);
    focal length gives about 75 degrees vertical field of view like the MuJoCo camera.
"""
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config/sensing_monolidar.yaml").read_text())
LIDAR_SEES_ARM = True


def lidar_pattern_args():
    L = CONFIG["lidar"]
    lo, hi = L["elevation_deg"]
    return dict(channels=int(round((hi - lo) / L["elevation_step_deg"])) + 1, vertical_fov_range=(lo, hi),
                horizontal_fov_range=(0.0, 360.0), horizontal_res=L["azimuth_step_deg"])


def build_wrist_camera(prim_path, offset_cfg, width=None, height=None):
    """TiledCameraCfg for the gripper camera. RGB only: a monocular camera has no depth channel here."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg
    cam = CONFIG["camera"]
    return TiledCameraCfg(prim_path=prim_path, offset=offset_cfg, data_types=["rgb"],
                          width=width or cam["width"], height=height or cam["height"],
                          spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955))


def build_lidar(body, base_prim, targets=("/World/ground",)):
    """Ray-caster lidar on `base_prim`, offset by the per-body mast mount; hits the prims in `targets`."""
    global LIDAR_SEES_ARM
    from isaaclab.sensors.ray_caster import patterns
    pat = patterns.LidarPatternCfg(**lidar_pattern_args())
    mount = tuple(CONFIG["lidar"]["mount_m"][body])
    try:
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg as Cfg
        extra = dict(mesh_prim_paths=[Cfg.RaycastTargetCfg(prim_expr=p, track_mesh_transforms=True)
                                      for p in (*targets, base_prim.rsplit("/", 1)[0] + "/.*")])
    except ImportError:
        from isaaclab.sensors.ray_caster import RayCasterCfg as Cfg
        extra = dict(mesh_prim_paths=list(targets))
        LIDAR_SEES_ARM = False
    return Cfg(prim_path=base_prim, offset=Cfg.OffsetCfg(pos=mount), attach_yaw_only=False, pattern_cfg=pat,
               debug_vis=False, max_distance=CONFIG["lidar"]["range_max_m"], **extra)
