from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .observation_space import RobotObservationSpace

class ExpertPolicy:
    def __init__(self, policy_dir: Path, joint_names: list[str]) -> None:
        self.obs_space = RobotObservationSpace(policy_dir / "env.yaml", joint_names)

        policy_paths = [p for p in policy_dir.iterdir() if p.suffix in (".pt", ".onnx")]
        assert len(policy_paths) == 1
        self.policy_path = policy_paths[0]

        self.control_dt = self.obs_space.control_dt
        self.command_ranges = self.obs_space.command_ranges
        self.default_joint_pos = self.obs_space.default_joint_pos
        self.enabled_joints_idx = self.obs_space.enabled_joints_idx
        self.kps = self.obs_space.kps
        self.kds = self.obs_space.kds

        history_length = self.obs_space.config["history_length"]
        self.use_history = history_length is not None and history_length > 1
        self.observation_histories = (
            [deque(maxlen=history_length) for _ in self.obs_space.observation_func_names] if self.use_history else []
        )

        if self.policy_path.suffix == ".onnx":

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(self.policy_path), sess_options=so)
            self.input_name = self.session.get_inputs()[0].name
            self._infer = self._infer_onnx
        else:
            self.torch_policy = torch.jit.load(str(self.policy_path)).to("cpu")
            self._infer = self._infer_torch

        self.command = np.zeros(3)
        self.counter = 0
        self.prev_actions = np.zeros(self.obs_space.num_actions)

    def set_command(self, command: np.ndarray) -> None:
        self.command = command

    def reset(self) -> None:
        self.counter = 0
        self.prev_actions = np.zeros(self.obs_space.num_actions)
        for history in self.observation_histories:
            history.clear()

    def step(self, full_state: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.counter += 1
        qpos_enabled = full_state["qpos"][self.enabled_joints_idx]
        qvel_enabled = full_state["qvel"][self.enabled_joints_idx]

        terms = self.obs_space.compute_terms(
            qpos_enabled,
            qvel_enabled,
            full_state["base_orientation"],
            full_state["base_angular_vel"],
            self.prev_actions,
            self.command,
            self.counter,
        )
        single_step_obs = self.obs_space.flatten_terms(terms)
        policy_input = self._stack_history(terms) if self.use_history else single_step_obs

        raw_actions = self._infer(policy_input)
        self.prev_actions = raw_actions

        q_whole = self.obs_space.scale_raw_action(raw_actions)

        return single_step_obs, raw_actions, q_whole

    def _infer_onnx(self, observations: np.ndarray) -> np.ndarray:
        obs = np.expand_dims(observations, axis=0)
        return self.session.run(None, {self.input_name: obs})[0].flatten()

    def _infer_torch(self, observations: np.ndarray) -> np.ndarray:
        obs_tensor = torch.from_numpy(observations).unsqueeze(0)
        return self.torch_policy(obs_tensor).detach().numpy().squeeze()

    def _stack_history(self, terms: list[np.ndarray]) -> np.ndarray:
        for term, history in zip(terms, self.observation_histories, strict=True):
            if not history:
                history.extend([term] * history.maxlen)
            else:
                history.append(term)

        return np.concatenate([np.array(h, dtype=np.float32).flatten() for h in self.observation_histories])
