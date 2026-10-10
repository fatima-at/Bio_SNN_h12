from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

class MujocoEnv:
    def __init__(
        self,
        scene_path: Path,
        simulation_dt: float,
        reset_keyframe: str = "standing",
        render: bool = False,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.model.opt.integrator = 3
        self.model.opt.timestep = simulation_dt
        self.data = mujoco.MjData(self.model)
        self.simulation_dt = simulation_dt

        self.keyframe_id = self.model.keyframe(reset_keyframe).id
        self.model.eq_active0[0] = False

        assert self.model.nu == self.model.njnt - 1

        self.joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id + 1)
            for joint_id in range(self.model.njnt - 1)
        ]

        self.ctrl_idx = np.empty(self.model.nu, dtype=int)
        for act_id in range(self.model.nu):
            jnt_id = self.model.actuator_trnid[act_id, 0]
            self.ctrl_idx[jnt_id - 1] = act_id

        self.viewer = mujoco.viewer.launch_passive(self.model, self.data) if render else None

        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.keyframe_id)
        mujoco.mj_forward(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()

    def step(
        self,
        control_dt: float,
        q_ref: np.ndarray,
        dq_ref: np.ndarray,
        kps: np.ndarray,
        kds: np.ndarray,
    ) -> None:
        nb_steps = round(control_dt / self.simulation_dt)
        for _ in range(nb_steps):
            state = self.get_robot_state()
            torques = kps * (q_ref - state["qpos"]) + kds * (dq_ref - state["qvel"])
            self.data.ctrl[self.ctrl_idx] = torques
            mujoco.mj_step(self.model, self.data)

        if self.viewer is not None:
            self.viewer.sync()

    def get_robot_state(self) -> dict[str, np.ndarray]:
        return {
            "base_pos": self.data.qpos[:3].copy(),
            "base_orientation": self.data.qpos[3:7].copy(),
            "qpos": self.data.qpos[7:].copy(),
            "base_lin_vel": self.data.qvel[:3].copy(),
            "base_angular_vel": self.data.qvel[3:6].copy(),
            "qvel": self.data.qvel[6:].copy(),
        }

    def is_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
