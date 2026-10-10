import argparse
from pathlib import Path

import numpy as np
import torch

from snn.res_replica import ResReplicaSNN, load_model
from snn.data_utils import load_episodes_h5


@torch.no_grad()
def probe(model, xs):
    st = model.init_state(xs.shape[1], xs.device)
    zsum = torch.zeros(model.n_hidden, device=xs.device)
    n = 0
    outs = []
    for t in range(xs.shape[0]):
        xn = model.normalize(xs[t])
        for _ in range(model.k_sub):
            y, st = model._sub_step(xn, st)
            zsum += st["z"].sum(0)
            n += st["z"].numel()
        outs.append(y)
    return torch.stack(outs, 0), float(zsum.sum() / max(n, 1)), float((zsum == 0).float().mean())


def main():
    root = Path(__file__).parent.parent
    p = argparse.ArgumentParser(description="Diagnose replica drive: firing rate, dead units, output scale vs expert.")
    p.add_argument("--dataset", type=Path, default=root / "dataset" / "expert_dataset.h5")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--n-hidden", type=int, default=512)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--w-scale", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0, 8.0])
    p.add_argument("--gamma", type=float, default=0.6)
    p.add_argument("--het-tau", action="store_true")
    args = p.parse_args()

    eps = load_episodes_h5(args.dataset)
    all_obs = np.concatenate([o for o, _ in eps], 0)
    obs_mean = torch.tensor(all_obs.mean(0), dtype=torch.float32)
    obs_std = torch.tensor(all_obs.std(0) + 1e-6, dtype=torch.float32)
    chunk = eps[: args.episodes]
    t_len = min(args.steps, min(o.shape[0] for o, _ in chunk))
    xs = torch.stack([torch.from_numpy(o[:t_len]) for o, _ in chunk], 1)
    ys_exp = torch.stack([torch.from_numpy(a[:t_len]) for _, a in chunk], 1)
    exp_rms = float(ys_exp.pow(2).mean().sqrt())
    print(f"expert action RMS = {exp_rms:.4f}   ({len(chunk)} episodes x {t_len} control steps)\n")

    if args.model is not None:
        m = load_model(args.model)
        y, rate, dead = probe(m, xs)
        rms = float(y.pow(2).mean().sqrt())
        print(f"{args.model.name}: rate={rate:.4f}/sub-step ({rate * 500:.1f} Hz)  dead={dead:.1%}  "
              f"|y|RMS={rms:.4f}  ratio={rms / exp_rms:.2f}")
        return

    for ws in args.w_scale:
        m = ResReplicaSNN(xs.shape[2], ys_exp.shape[2], n_hidden=args.n_hidden, conn="distance",
                          stp=True, het_tau=args.het_tau, gamma=args.gamma, w_scale=ws, seed=0)
        m.obs_mean.copy_(obs_mean)
        m.obs_std.copy_(obs_std)
        y, rate, dead = probe(m, xs)
        rms = float(y.pow(2).mean().sqrt())
        print(f"w_scale={ws:4.1f}: rate={rate:.4f}/sub-step ({rate * 500:6.1f} Hz)  dead={dead:6.1%}  "
              f"|y|RMS={rms:.4f}  ratio_to_expert={rms / exp_rms:5.2f}")


if __name__ == "__main__":
    main()
