from pathlib import Path

import numpy as np
import yaml

TERM_DIMS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "generated_commands": 3,
    "joint_pos_rel": None,
    "joint_vel_rel": None,
    "last_action": None,
    "sin_phase": 1,
    "cos_phase": 1,
}

REWARD_INPUT_SCALE = 1.5

class RobotObservationSpace:
    def __init__(self, env_yaml_path: Path, joint_names: list[str], include_reward_input: bool = False) -> None:
        with env_yaml_path.open() as f:
            self.config = yaml.safe_load(f)
        self.include_reward_input = include_reward_input

        self.joint_names = joint_names
        num_joints = len(joint_names)
        self.kps = np.empty(num_joints)
        self.kds = np.empty(num_joints)
        self.default_joint_pos = np.empty(num_joints)

        enabled_joints_idx = []
        for joint_id, joint_name in enumerate(joint_names):
            joint_cfg = next(j for j in self.config["joints"] if j["name"] == joint_name)
            self.kps[joint_id] = joint_cfg["kp"]
            self.kds[joint_id] = joint_cfg["kd"]
            self.default_joint_pos[joint_id] = joint_cfg["default_joint_pos"]
            if joint_cfg["enabled"]:
                enabled_joints_idx.append(joint_id)
        self.enabled_joints_idx = np.array(enabled_joints_idx)
        self.enabled_default_joint_pos = self.default_joint_pos[self.enabled_joints_idx]
        self.num_actions = len(self.enabled_joints_idx)

        self.control_dt = self.config["control_dt"]
        self.action_scale = self.config["action_scale"]
        self.velocity_deadzone = self.config["velocity_deadzone"]
        self.command_ranges = {name: np.array(bounds) for name, bounds in self.config["command_ranges"].items()}

        self.observation_func_names = [obs["name"] for obs in self.config["observations"]]
        self.observation_scales = [obs.get("scale", 1) for obs in self.config["observations"]]

        term_dims = {**TERM_DIMS, "joint_pos_rel": self.num_actions, "joint_vel_rel": self.num_actions, "last_action": self.num_actions}
        self.observation_term_dims = [term_dims[name] for name in self.observation_func_names]
        self.observation_dim = sum(self.observation_term_dims) + (1 if include_reward_input else 0)

        self.period = 0.8

    def append_reward(self, flat_obs: np.ndarray, reward: float | None) -> np.ndarray:

        if not self.include_reward_input:
            return flat_obs
        r = 0.0 if reward is None else float(np.clip(reward / REWARD_INPUT_SCALE, 0.0, 1.0))
        return np.concatenate([flat_obs, np.array([r], dtype=flat_obs.dtype)])

    def compute_terms(
        self,
        qpos_enabled: np.ndarray,
        qvel_enabled: np.ndarray,
        base_orientation: np.ndarray,
        base_angular_vel: np.ndarray,
        prev_actions: np.ndarray,
        command: np.ndarray,
        counter: int,
    ) -> list[np.ndarray]:
        funcs = {
            "base_ang_vel": lambda: base_angular_vel,
            "projected_gravity": lambda: self._projected_gravity(base_orientation),
            "generated_commands": lambda: self._generated_commands(command),
            "joint_pos_rel": lambda: qpos_enabled - self.enabled_default_joint_pos,
            "joint_vel_rel": lambda: qvel_enabled,
            "last_action": lambda: prev_actions,
            "sin_phase": lambda: self._sin_phase(counter),
            "cos_phase": lambda: self._cos_phase(counter),
        }
        return [
            scale * funcs[name]()
            for name, scale in zip(self.observation_func_names, self.observation_scales, strict=True)
        ]

    def flatten_terms(self, terms: list[np.ndarray]) -> np.ndarray:
        return np.hstack(terms, dtype=np.float32)

    def scale_raw_action(self, raw_action: np.ndarray) -> np.ndarray:
        q_ref = self.action_scale * raw_action + self.enabled_default_joint_pos
        q_whole = self.default_joint_pos.copy()
        q_whole[self.enabled_joints_idx] = q_ref
        return q_whole

    def _projected_gravity(self, base_orientation: np.ndarray) -> np.ndarray:
        qw, qx, qy, qz = base_orientation
        gravity = np.zeros(3)
        gravity[0] = 2 * (-qz * qx + qw * qy)
        gravity[1] = -2 * (qz * qy + qw * qx)
        gravity[2] = 1 - 2 * (qw * qw + qz * qz)
        return gravity

    def _generated_commands(self, command: np.ndarray) -> np.ndarray:
        command = command.copy()
        command[np.abs(command) < self.velocity_deadzone] = 0.0
        return command

    def _sin_phase(self, counter: int) -> float:
        phase = (counter * self.control_dt) % self.period / self.period
        return np.sin(2 * np.pi * phase)

    def _cos_phase(self, counter: int) -> float:
        phase = (counter * self.control_dt) % self.period / self.period
        return np.cos(2 * np.pi * phase)
