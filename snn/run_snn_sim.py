import argparse
from pathlib import Path

import numpy as np

from sim import MujocoEnv, run_episode, sample_command

def parse_args():
    root = Path(__file__).parent.parent
    p = argparse.ArgumentParser(description="Roll out (and optionally render) a trained spiking policy.")
    p.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    p.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--expert", action="store_true", help="run the ONNX expert (the ceiling baseline) instead of a checkpoint")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num-episodes", type=int, default=5)
    p.add_argument("--episode-length", type=float, default=10.0)
    p.add_argument("--simulation-dt", type=float, default=0.001)
    p.add_argument("--fall-height", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true")
    p.add_argument("--real-time", action="store_true")
    p.add_argument("--command", type=float, nargs=3, default=None)
    return p.parse_args()

def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    env = MujocoEnv(args.scene, args.simulation_dt, render=args.render)
    if args.expert:
        from sim.expert_policy import ExpertPolicy

        policy = ExpertPolicy(args.policy_dir, env.joint_names)
    else:
        assert args.model is not None, "provide --model (a checkpoint), or use --expert"
        from snn.res_replica import ResReplicaPolicy

        policy = ResReplicaPolicy(args.policy_dir, env.joint_names, args.model, device=args.device)
    num_steps = round(args.episode_length / policy.control_dt)

    survivals = []
    try:
        for ep in range(args.num_episodes):
            if not env.is_running():
                break
            command = np.array(args.command, dtype=float) if args.command is not None else sample_command(rng, policy.command_ranges)
            data = run_episode(env, policy, command, args.episode_length, args.fall_height, args.real_time or args.render)
            steps = len(data["rewards"])
            survival = steps / num_steps
            survivals.append(survival)
            fell = bool(data["base_pos"][-1][2] < args.fall_height) if steps else True
            mean_reward = data["rewards"].mean() if steps else float("nan")
            print(f"episode {ep}: command={command.round(2)}  survival={survival:.0%}  steps={steps}  fell={fell}  mean_reward={mean_reward:.3f}")
    finally:
        env.close()
    if survivals:
        print(f"mean survival over {len(survivals)} episodes: {np.mean(survivals):.0%}")

if __name__ == "__main__":
    main()
