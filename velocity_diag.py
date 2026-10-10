import argparse
from pathlib import Path

import numpy as np

from eval_quality import COMMANDS, build_policy, short
from sim import MujocoEnv, run_episode
from sim.rollout_utils import quat_to_rot_matrix

AXES = ["vx", "vy", "yaw"]


def achieved(data, settle_steps):
    quats = data["base_quat"][settle_steps:]
    world_v = data["base_lin_vel"][settle_steps:]
    ang = data["base_ang_vel"][settle_steps:]
    if len(quats) == 0:
        return np.full(3, np.nan)
    body = np.array([quat_to_rot_matrix(q).T @ v for q, v in zip(quats, world_v)])
    return np.array([body[:, 0].mean(), body[:, 1].mean(), ang[:, 2].mean()])


def verdict(cmd, ach):
    if np.any(np.isnan(ach)):
        return "fell"
    idx = int(np.argmax(np.abs(cmd)))
    c = cmd[idx]
    if abs(c) < 1e-6:
        return f"drift {np.hypot(ach[0], ach[1]):.2f} m/s"
    a = ach[idx]
    tag = "OK" if a * c > 0 else "WRONG-DIR"
    return f"{AXES[idx]} {a / c:+.0%} {tag}"


def main():
    root = Path(__file__).parent
    p = argparse.ArgumentParser(description="Commanded vs. achieved body-frame velocity per command.")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--no-expert", action="store_true")
    p.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    p.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    p.add_argument("--episode-length", type=float, default=10.0)
    p.add_argument("--settle", type=float, default=2.0)
    p.add_argument("--simulation-dt", type=float, default=0.001)
    p.add_argument("--fall-height", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    env = MujocoEnv(args.scene, args.simulation_dt, render=False)
    targets = ([] if args.no_expert else ["expert"]) + list(args.models)

    for t in targets:
        policy, label = build_policy(t, args.policy_dir, env.joint_names, args.device)
        num_steps = round(args.episode_length / policy.control_dt)
        settle_steps = round(args.settle / policy.control_dt)
        print(f"\n=== {short(label)} ===")
        print(f"{'command':9s} {'surv':>5s} | {'cmd(vx,vy,yaw)':>22s} | {'achieved(vx,vy,yaw)':>24s} | verdict")
        for name, cmd in COMMANDS.items():
            data = run_episode(env, policy, np.array(cmd, dtype=float), args.episode_length, args.fall_height, False)
            steps = len(data["rewards"])
            surv = steps / num_steps
            ach = achieved(data, settle_steps) if steps > settle_steps else np.full(3, np.nan)
            c = np.array(cmd, dtype=float)
            cs = f"({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f})"
            as_ = "  fell / too short  " if np.any(np.isnan(ach)) else f"({ach[0]:+.2f},{ach[1]:+.2f},{ach[2]:+.2f})"
            print(f"{name:9s} {surv:>4.0%} | {cs:>22s} | {as_:>24s} | {verdict(c, ach)}")
    env.close()


if __name__ == "__main__":
    main()
