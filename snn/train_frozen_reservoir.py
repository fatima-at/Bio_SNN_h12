import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sim import MujocoEnv, sample_command
from sim.expert_policy import ExpertPolicy
from sim.observation_space import RobotObservationSpace
from snn.res_replica import ResReplicaSNN, save_model
from snn.data_utils import eval_survival, load_episodes_h5, rollout


@torch.no_grad()
def accumulate(model, episodes, device, chunk, G, C, sy2, n, verbose=True):
    done = 0
    for i in range(0, len(episodes), chunk):
        grp = episodes[i : i + chunk]
        b = len(grp)
        t_len = max(o.shape[0] for o, _ in grp)
        xs = torch.zeros(t_len, b, model.n_in)
        ys = torch.zeros(t_len, b, model.n_out)
        m = torch.zeros(t_len, b)
        for j, (o, a) in enumerate(grp):
            t = o.shape[0]
            xs[:t, j] = torch.from_numpy(o)
            ys[:t, j] = torch.from_numpy(a)
            m[:t, j] = 1.0
        xs, ys, m = xs.to(device), ys.to(device), m.to(device)
        st = model.init_state(b, device)
        h = torch.zeros(b, model.n_hidden, device=device)
        for t in range(t_len):
            xn = model.normalize(xs[t])
            for _ in range(model.k_sub):
                _, st = model._sub_step(xn, st)
                h = model.kappa * h + st["z"]
            keep = m[t] > 0.5
            if keep.any():
                hk = h[keep].double()
                yk = ys[t][keep].double()
                G += hk.t() @ hk
                C += hk.t() @ yk
                sy2 += float((yk * yk).sum())
                n += int(hk.shape[0])
        done += b
        if verbose:
            print(f"    reservoir pass: {done}/{len(episodes)} episodes", flush=True)
    return G, C, sy2, n


def fit_readout(G, C, sy2, n, n_out, grid):
    eye = torch.eye(G.shape[0], dtype=G.dtype)
    scale = float(torch.diagonal(G).sum()) / G.shape[0]
    out = []
    for f in grid:
        W = torch.linalg.solve(G + f * scale * eye, C)
        num = sy2 - 2.0 * float((W * C).sum()) + float((W * (G @ W)).sum())
        out.append((max(num, 0.0) / (n * n_out), f, W))
    out.sort(key=lambda r: r[0])
    return out


def main():
    root = Path(__file__).parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    p.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    p.add_argument("--dataset", type=Path, default=root / "dataset" / "expert_dataset.h5")
    p.add_argument("--out-dir", type=Path, default=root / "snn" / "artifacts")
    p.add_argument("--tag", type=str, default="res_frozen_seed0")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--n-hidden", type=int, default=512)
    p.add_argument("--dt-ms", type=float, default=2.0)
    p.add_argument("--t-ref-ms", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.6)
    p.add_argument("--w-scale", type=float, default=3.0)
    p.add_argument("--b-adapt", type=float, default=0.2)
    p.add_argument("--obs-clip", type=float, default=5.0)
    p.add_argument("--chunk", type=int, default=25)
    p.add_argument("--dagger-rounds", type=int, default=14)
    p.add_argument("--episodes-per-round", type=int, default=16)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--episode-length", type=float, default=10.0)
    p.add_argument("--simulation-dt", type=float, default=0.001)
    p.add_argument("--fall-height", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = [1e-8, 1e-6, 1e-4, 1e-2, 1e0]

    env = MujocoEnv(args.scene, args.simulation_dt, render=False)
    obs_space = RobotObservationSpace(args.policy_dir / "env.yaml", env.joint_names)
    num_steps = round(args.episode_length / obs_space.control_dt)

    episodes = load_episodes_h5(args.dataset)
    all_obs = np.concatenate([o for o, _ in episodes], 0)

    model = ResReplicaSNN(obs_space.observation_dim, obs_space.num_actions, n_hidden=args.n_hidden,
                          dt_ms=args.dt_ms, ctrl_dt_ms=obs_space.control_dt * 1000.0, conn="distance",
                          stp=True, gamma=args.gamma, het_tau=True, t_ref_ms=args.t_ref_ms,
                          w_scale=args.w_scale, obs_clip=args.obs_clip, b_adapt=args.b_adapt,
                          seed=args.seed).to(args.device)
    with torch.no_grad():
        model.obs_mean.copy_(torch.tensor(all_obs.mean(0), dtype=torch.float32))
        model.obs_std.copy_(torch.tensor(all_obs.std(0) + 1e-6, dtype=torch.float32))
    model.eval()

    print(f"frozen reservoir [seed={args.seed}]: {args.n_hidden} neurons ({model.n_e}E/{model.n_i}I), "
          f"k_sub={model.k_sub} @ dt={args.dt_ms}ms, {len(episodes)} expert episodes, device={args.device}")
    print("  W_in and W_rec frozen at initialisation; only the linear readout W_out is refitted each round")

    H = model.n_hidden
    G = torch.zeros(H, H, dtype=torch.float64)
    C = torch.zeros(H, model.n_out, dtype=torch.float64)
    sy2, n = 0.0, 0

    t0 = time.time()
    G, C, sy2, n = accumulate(model, episodes, args.device, args.chunk, G, C, sy2, n)
    fits = fit_readout(G, C, sy2, n, model.n_out, grid)
    loss, lamf, W = fits[0]
    with torch.no_grad():
        model.W_out.copy_(W.t().float().to(args.device))
    surv = eval_survival(model, obs_space, env, np.random.default_rng(args.seed),
                         args.eval_episodes, args.device, args.fall_height, num_steps)
    print(f"  BC done: loss={loss:.4f} (lam={lamf:g}*scale)  survival={surv:.0%}  ({time.time() - t0:.0f}s)", flush=True)

    expert = ExpertPolicy(args.policy_dir, env.joint_names)
    best = surv
    save_model(args.out_dir / f"{args.tag}_best.pt", model)
    history = [{"round": -1, "loss": loss, "survival": surv}]

    for r in range(args.dagger_rounds):
        t1 = time.time()
        new_eps, round_survs = [], []
        for _ in range(args.episodes_per_round):
            command = sample_command(rng, obs_space.command_ranges)
            s, labeled = rollout(model, obs_space, env, command, args.device,
                                 args.fall_height, num_steps, expert=expert)
            round_survs.append(s)
            if labeled is not None:
                new_eps.append(labeled)
        if new_eps:
            G, C, sy2, n = accumulate(model, new_eps, args.device, args.chunk, G, C, sy2, n, verbose=False)
        fits = fit_readout(G, C, sy2, n, model.n_out, grid)
        loss, lamf, W = fits[0]
        with torch.no_grad():
            model.W_out.copy_(W.t().float().to(args.device))
        surv = eval_survival(model, obs_space, env, np.random.default_rng(args.seed + 1000 + r),
                             args.eval_episodes, args.device, args.fall_height, num_steps)
        improved = surv > best
        if improved:
            best = surv
            save_model(args.out_dir / f"{args.tag}_best.pt", model)
        history.append({"round": r, "rollout_survival": float(np.mean(round_survs)),
                        "loss": loss, "eval_survival": surv})
        print(f"  DAgger round {r}: rollout={np.mean(round_survs):.0%}  loss={loss:.4f}  "
              f"eval={surv:.0%}  best={best:.0%}  n_samples={n}  ({time.time() - t1:.0f}s)"
              f"{'  *' if improved else ''}", flush=True)

    with (args.out_dir / f"{args.tag}_history.json").open("w") as fjs:
        json.dump({"best_survival": best, "learning_rule": "frozen", "model": "res_replica",
                   "history": history}, fjs, indent=2)
    env.close()
    print(f"FROZEN RESERVOIR seed={args.seed}: best survival={best:.0%}  final BC loss={loss:.4f}")


if __name__ == "__main__":
    main()
