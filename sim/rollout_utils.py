import time
from typing import Protocol

import h5py
import numpy as np

from .mujoco_env import MujocoEnv

REWARD_STD_SQ = 0.25
REWARD_WEIGHTS = {"lin_vel": 1.0, "ang_vel": 0.5}

class ControlPolicy(Protocol):
    control_dt: float
    default_joint_pos: np.ndarray
    kps: np.ndarray
    kds: np.ndarray

    def reset(self) -> None: ...
    def set_command(self, command: np.ndarray) -> None: ...
    def step(self, full_state: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

def quat_to_rot_matrix(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat
    return np.array(
        [
            [1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx**2 + qy**2)],
        ]
    )

def compute_reward(state: dict[str, np.ndarray], command: np.ndarray) -> float:
    body_lin_vel = quat_to_rot_matrix(state["base_orientation"]).T @ state["base_lin_vel"]
    lin_vel_error = np.sum((command[:2] - body_lin_vel[:2]) ** 2)
    ang_vel_error = (command[2] - state["base_angular_vel"][2]) ** 2

    track_lin_vel = np.exp(-lin_vel_error / REWARD_STD_SQ)
    track_ang_vel = np.exp(-ang_vel_error / REWARD_STD_SQ)
    return REWARD_WEIGHTS["lin_vel"] * track_lin_vel + REWARD_WEIGHTS["ang_vel"] * track_ang_vel

def sample_command(rng: np.random.Generator, command_ranges: dict[str, np.ndarray]) -> np.ndarray:
    return np.array(
        [
            rng.uniform(command_ranges["lin_vel_x"][0], command_ranges["lin_vel_x"][1]),
            rng.uniform(command_ranges["lin_vel_y"][0], command_ranges["lin_vel_y"][1]),
            rng.uniform(command_ranges["ang_vel_z"][0], command_ranges["ang_vel_z"][1]),
        ]
    )

def run_episode(
    env: MujocoEnv,
    policy: ControlPolicy,
    command: np.ndarray,
    episode_length: float,
    fall_height: float,
    real_time: bool,
) -> dict[str, np.ndarray]:
    env.reset()
    policy.reset()
    policy.set_command(command)

    num_steps = round(episode_length / policy.control_dt)
    log: dict[str, list] = {
        "observations": [],
        "actions": [],
        "joint_pos_targets": [],
        "qpos": [],
        "qvel": [],
        "base_pos": [],
        "base_quat": [],
        "base_lin_vel": [],
        "base_ang_vel": [],
        "commands": [],
        "rewards": [],
        "dones": [],
        "timestamps": [],
    }

    dq_ref = np.zeros_like(policy.default_joint_pos)
    for step_idx in range(num_steps):
        step_start = time.perf_counter()

        state = env.get_robot_state()
        observations, raw_actions, q_whole = policy.step(state)
        env.step(policy.control_dt, q_whole, dq_ref, policy.kps, policy.kds)

        new_state = env.get_robot_state()
        reward = compute_reward(new_state, command)
        fallen = new_state["base_pos"][2] < fall_height
        done = fallen or step_idx == num_steps - 1

        log["observations"].append(observations)
        log["actions"].append(raw_actions)
        log["joint_pos_targets"].append(q_whole)
        log["qpos"].append(new_state["qpos"])
        log["qvel"].append(new_state["qvel"])
        log["base_pos"].append(new_state["base_pos"])
        log["base_quat"].append(new_state["base_orientation"])
        log["base_lin_vel"].append(new_state["base_lin_vel"])
        log["base_ang_vel"].append(new_state["base_angular_vel"])
        log["commands"].append(command)
        log["rewards"].append(reward)
        log["dones"].append(done)
        log["timestamps"].append(step_idx * policy.control_dt)

        if real_time:
            time_to_wait = policy.control_dt - (time.perf_counter() - step_start)
            if time_to_wait > 0:
                time.sleep(time_to_wait)

        if not env.is_running():
            break
        if done:
            break

    return {key: np.asarray(values) for key, values in log.items()}

def save_episode(h5_file: h5py.File, episode_idx: int, episode_data: dict[str, np.ndarray]) -> None:
    group = h5_file.create_group(f"data/demo_{episode_idx}")
    for key, values in episode_data.items():
        group.create_dataset(key, data=values, compression="gzip")
