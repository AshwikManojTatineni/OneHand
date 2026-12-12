"""What a stack must provide to be scored by `isaac/scripts/run_stack.py eval --stack route_a:<checkpoint id>`.

The environment hands every stack the same two sensors (config/sensing_monolidar.yaml) and nothing else:
  obs["wrist_rgb"]       (envs, H, W, 3) uint8, the gripper camera
  obs["lidar_hits_w"]    (envs, rays, 3) world-frame lidar returns (arm included when the multi-mesh caster is available)
  obs["proprio"]         (envs, 9) arm and finger joint positions (what the encoders read)
  obs["instruction"]     the task sentence from protocol.yaml
It returns the environment's own action: (envs, 8) in [-1, 1], seven joint-position deltas and the gripper command
(the same action space the PPO policy uses). A VLA that outputs end-effector deltas converts them with interface K
(xbody/kinematics.py: body-agnostic IK, variants newton / dls / hqp) before returning; that conversion is part of
the adapter and is the "adapter" the benchmark measures.

Adding a stack = a subclass here + one line in ADAPTERS. Until then `get_adapter` returns a placeholder that raises
with the list of what is missing, so run_stack.py fails early and clearly instead of scoring nonsense.
"""
from abc import ABC, abstractmethod


class PolicyAdapter(ABC):
    id: str = ""
    body: str = "franka"

    @abstractmethod
    def load(self, checkpoint_dir, device):
        """Load frozen weights. No weight is ever updated (protocol.yaml: no_training_rule)."""

    @abstractmethod
    def reset(self, instruction, num_envs):
        """Start a new batch of episodes (clear action chunks, planner state, language embedding)."""

    @abstractmethod
    def act(self, obs):
        """obs dict as above -> (envs, 8) action tensor in [-1, 1]."""


class Missing(PolicyAdapter):
    def __init__(self, id, needs=""):
        self.id, self.needs = id, needs

    def _fail(self):
        raise NotImplementedError(
            f"No adapter written for '{self.id}'. Write onehand_isaac/adapters/{self.id}.py (a PolicyAdapter), "
            f"register it in adapters/base.py ADAPTERS, and download the checkpoint listed in registry/checkpoints.yaml."
            + (f" Needs: {self.needs}." if self.needs else ""))

    def load(self, checkpoint_dir, device):
        self._fail()

    def reset(self, instruction, num_envs):
        self._fail()

    def act(self, obs):
        self._fail()


ADAPTERS = {}   # id -> PolicyAdapter subclass; filled as adapters are written


def get_adapter(stack_id, needs=""):
    cls = ADAPTERS.get(stack_id)
    return cls() if cls else Missing(stack_id, needs)
