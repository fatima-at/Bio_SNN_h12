import argparse
from pathlib import Path

import numpy as np
import torch

from sim import MujocoEnv, run_episode

COMMANDS = {
    "forward": [0.5, 0.0, 0.0],
    "backward": [-0.5, 0.0, 0.0],
    "left": [0.0, 0.5, 0.0],
    "right": [0.0, -0.5, 0.0],
    "turn": [0.0, 0.0, 0.5],
    "stand": [0.0, 0.0, 0.0],
}


def build_policy(path, policy_dir, joint_names, device):
    if path == "expert":
        from sim.expert_policy import ExpertPolicy

        return ExpertPolicy(policy_dir, joint_names), "expert"
    from snn.res_replica import ResReplicaPolicy

    return ResReplicaPolicy(policy_dir, joint_names, path, device=device, verbose=False), Path(path).stem


def eval_cmd(policy, env, command, episode_length, fall_height):
    data = run_episode(env, policy, np.array(command, dtype=float), episode_length, fall_height, False)
    steps = len(data["rewards"])
    num_steps = round(episode_length / policy.control_dt)
    survival = steps / num_steps
    reward = float(data["rewards"].mean()) if steps else float("nan")
    return survival, reward


def short(label):
    import re

    s = re.sub(r"_seed\d+", "", label)
    s = re.sub(r"_(best|last)$", "", s)
    s = s.replace("snn_", "alif_").replace("_distance", "_dist").replace("_stp", "").replace("_bio", "")
    return s[:24]


def main():
    root = Path(__file__).parent
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="checkpoint .pt paths")
    p.add_argument("--no-expert", action="store_true")
    p.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    p.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    p.add_argument("--episode-length", type=float, default=10.0)
    p.add_argument("--simulation-dt", type=float, default=0.001)
    p.add_argument("--fall-height", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    env = MujocoEnv(args.scene, args.simulation_dt, render=False)
    targets = ([] if args.no_expert else ["expert"]) + list(args.models)

    surv = {}
    rew = {}
    labels = []
    for t in targets:
        policy, label = build_policy(t, args.policy_dir, env.joint_names, args.device)
        labels.append(label)
        surv[label], rew[label] = {}, {}
        for name, cmd in COMMANDS.items():
            s, r = eval_cmd(policy, env, cmd, args.episode_length, args.fall_height)
            surv[label][name], rew[label][name] = s, r
        print(f"done: {label}")
    env.close()

    cmds = list(COMMANDS)
    exp = rew.get("expert")

    def table(title, data, fmt):
        print("\n=== " + title + " ===")
        print(f"{'policy':24s} " + " ".join(f"{c:>9s}" for c in cmds))
        for lab in labels:
            print(f"{short(lab):24s} " + " ".join(f"{fmt(data[lab][c]):>9s}" for c in cmds))

    table("SURVIVAL", surv, lambda v: f"{v:.0%}")
    table("TRACKING REWARD (mean)", rew, lambda v: f"{v:.3f}")
    if exp is not None:
        pct = {lab: {c: 100.0 * rew[lab][c] / exp[c] if exp[c] else float("nan") for c in cmds} for lab in labels}
        table("REWARD AS % OF EXPERT", pct, lambda v: f"{v:.0f}%")

    print("\n% --- LaTeX (survival) ---")
    print("\\begin{tabular}{l" + "c" * len(cmds) + "}\n\\toprule")
    print(" & " + " & ".join(cmds) + " \\\\\n\\midrule")
    for lab in labels:
        print(short(lab) + " & " + " & ".join(f"{surv[lab][c]:.0%}".replace("%", "\\%") for c in cmds) + " \\\\")
    print("\\bottomrule\n\\end{tabular}")


if __name__ == "__main__":
    main()
