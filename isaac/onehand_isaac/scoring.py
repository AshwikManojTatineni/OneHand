"""Stage scoring for the Isaac Lab task, shared by every stack evaluated in Isaac (PPO, VLAs, world models).

Moved out of isaac/scripts/run.py unchanged so any policy callable can be scored the same way: the five stages
and thresholds of protocol.yaml, finger-cube contact sensors for "both jaws touch", geometric post contact.
"""
import torch

from onehand_isaac.pick_place_post_env import LAYOUT, TABLE_Z


def score_policy(env_cfg, base, wrapped, policy, sensors, n, proto):
    """Run one episode per environment under `policy(obs) -> action` and return (stages, post_contact_rate).

    `obs` is whatever `wrapped.reset()` / `wrapped.step()` return (the RSL-RL wrapper's policy observation); a
    stack that needs other inputs (stereo RGB and depth, radar, language) reads them from `base` inside its own callable.
    """
    obs, _ = wrapped.reset()
    dev, dt = base.device, base.step_dt
    stage = torch.zeros(n, dtype=torch.long, device=dev)
    held_t, lift_t, rest_t = (torch.zeros(n, device=dev) for _ in range(3))
    post_hit = torch.zeros(n, dtype=torch.bool, device=dev)
    plate = torch.tensor(LAYOUT["plate_xy"], device=dev)
    for _ in range(int(env_cfg.episode_length_s / dt) - 1):
        with torch.inference_mode():
            obs, _, _, _ = wrapped.step(policy(obs))
        tcp, _ = base._tcp()
        cube, _ = base._cube()
        touch = torch.stack([(s.data.force_matrix_w.norm(dim=-1).sum(dim=(1, 2)) > 0.05) for s in sensors], -1).all(-1)
        jaws_open = base.targets[:, base.finger_ids].mean(-1) >= 0.9 * 0.04
        lifted = cube[:, 2] - TABLE_Z >= proto["3_lift"]["height_m"]
        over = torch.linalg.norm(cube[:, :2] - plate, dim=-1) <= LAYOUT["plate_r"]
        speed = torch.linalg.norm(base.cube.data.root_lin_vel_w, dim=-1)
        stage = torch.where((stage == 0) & (torch.linalg.norm(tcp - cube, dim=-1) <= proto["1_reach"]["gripper_to_object_m"]), 1, stage)
        held_t = torch.where(touch & (stage >= 1), held_t + dt, 0)
        stage = torch.where((stage == 1) & (held_t >= proto["2_grasp"]["held_s"]), 2, stage)
        lift_t = torch.where(lifted & touch & (stage >= 2), lift_t + dt, 0)
        stage = torch.where((stage == 2) & (lift_t >= proto["3_lift"]["hold_s"]), 3, stage)
        stage = torch.where((stage == 3) & over & lifted, 4, stage)
        rest_t = torch.where((stage == 4) & over & (speed < 0.01) & jaws_open & ~touch, rest_t + dt, 0)
        stage = torch.where((stage == 4) & (rest_t >= proto["5_place"]["at_rest_s"]), 5, stage)
        hand = base.robot.data.body_pos_w[:, base.hand_idx] - base.scene.env_origins
        near = torch.stack([tcp, hand, cube], 1)
        post_hit |= ((torch.linalg.norm(near[..., :2] - base.post_xy, dim=-1) < LAYOUT["post_r"] + 0.005)
                     & (near[..., 2] < LAYOUT["post_h"])).any(-1)
    return stage.cpu().tolist(), float(post_hit.float().mean())
