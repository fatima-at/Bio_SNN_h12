import argparse
from pathlib import Path

import h5py
import numpy as np

from sim import ExpertPolicy, MujocoEnv, run_episode, sample_command, save_episode

def parse_args() -> argparse.Namespace:
    root = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    parser.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    parser.add_argument("--output", type=Path, default=root / "dataset" / "expert_dataset.h5")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--episode-length", type=float, default=10.0)
    parser.add_argument("--simulation-dt", type=float, default=0.001)
    parser.add_argument("--fall-height", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--real-time", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    env = MujocoEnv(args.scene, args.simulation_dt, render=args.render)
    policy = ExpertPolicy(args.policy_dir, env.joint_names)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as h5_file:
        h5_file.attrs["policy_dir"] = str(args.policy_dir)
        h5_file.attrs["scene"] = str(args.scene)
        h5_file.attrs["control_dt"] = policy.control_dt
        h5_file.attrs["joint_names"] = env.joint_names
        h5_file.attrs["enabled_joint_names"] = [env.joint_names[i] for i in policy.enabled_joints_idx]
        h5_file.attrs["observation_term_names"] = policy.obs_space.observation_func_names
        h5_file.attrs["observation_term_dims"] = policy.obs_space.observation_term_dims
        h5_file.attrs["observation_history_length_used_by_policy"] = policy.obs_space.config["history_length"]

        for episode_idx in range(args.num_episodes):
            if not env.is_running():
                break

            command = sample_command(rng, policy.command_ranges)
            episode_data = run_episode(env, policy, command, args.episode_length, args.fall_height, args.real_time)
            save_episode(h5_file, episode_idx, episode_data)

            print(f"Episode {episode_idx}: {len(episode_data['rewards'])} steps, command={command.round(2)}")

    env.close()
    print(f"Saved dataset to {args.output}")

if __name__ == "__main__":
    main()
