import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from snn.res_replica import ResReplicaSNN
from snn.data_utils import load_episodes_h5, make_batches


def run(eps, om, os_, lr, rate_reg, w_scale, n_hidden, epochs, batch, trunc, rule, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ResReplicaSNN(45, 12, n_hidden=n_hidden, conn="distance", stp=True, het_tau=True,
                      gamma=0.6, w_scale=w_scale, seed=seed)
    m.obs_mean.copy_(om)
    m.obs_std.copy_(os_)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    grads = {"eprop": m.eprop_grads, "ottt": m.ottt_grads, "stdp": m.stdp_grads}[rule]
    first, last, loss = None, None, float("nan")
    for ep in range(epochs):
        for xs, ys, mk in make_batches(eps, batch, "cpu", rng, trunc):
            loss, rate = grads(xs, ys, mk, rate_reg=rate_reg, rate_target=0.02)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            m.enforce()
            if first is None:
                first = rate
            last = rate
    return loss, first, last


def main():
    root = Path(__file__).parent.parent
    p = argparse.ArgumentParser(description="Cheap BC-only sweep to find a stable replica config.")
    p.add_argument("--dataset", type=Path, default=root / "dataset" / "expert_dataset.h5")
    p.add_argument("--rule", type=str, default="eprop", choices=["eprop", "ottt", "stdp"])
    p.add_argument("--n-hidden", type=int, default=128)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--trunc", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4])
    p.add_argument("--rate-reg", type=float, nargs="+", default=[0.0, 1e-2])
    p.add_argument("--w-scale", type=float, nargs="+", default=[3.0])
    args = p.parse_args()

    eps = load_episodes_h5(args.dataset)[: args.episodes]
    allo = np.concatenate([o for o, _ in eps], 0)
    om = torch.tensor(allo.mean(0), dtype=torch.float32)
    os_ = torch.tensor(allo.std(0) + 1e-6, dtype=torch.float32)
    base = float(np.mean(np.concatenate([a for _, a in eps], 0) ** 2))
    print(f"zero-output loss baseline = {base:.3f}  (loss must go well below this)\n")
    print(f"{'lr':>8} {'rate_reg':>9} {'w_scale':>8} | {'loss':>7} {'vs_base':>8} | "
          f"{'rate_0':>7} {'rate_N':>7} {'drift':>6} | verdict")

    rows = []
    for lr, rr, ws in itertools.product(args.lr, args.rate_reg, args.w_scale):
        loss, r0, rN = run(eps, om, os_, lr, rr, ws, args.n_hidden, args.epochs,
                           args.batch, args.trunc, args.rule, args.seed)
        ratio = loss / base
        drift = rN / max(r0, 1e-9)
        ok = ratio < 0.7 and 0.3 < drift < 3.0 and rN < 0.06
        rows.append((ratio, lr, rr, ws))
        print(f"{lr:8.1e} {rr:9.1e} {ws:8.1f} | {loss:7.3f} {ratio:8.2f} | "
              f"{r0:7.4f} {rN:7.4f} {drift:6.2f} | {'OK' if ok else 'unstable'}")

    rows.sort()
    print(f"\nbest by loss: lr={rows[0][1]:g} rate_reg={rows[0][2]:g} w_scale={rows[0][3]:g}")


if __name__ == "__main__":
    main()
