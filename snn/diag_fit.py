import numpy as np
import torch

from snn.res_replica import ResReplicaSNN
from snn.data_utils import load_episodes_h5, make_batches


def collect(m, eps, feat):
    Xs, Ys = [], []
    for o, a in eps:
        x = torch.from_numpy(o).unsqueeze(1)
        st = m.init_state(1, "cpu")
        rows = []
        with torch.no_grad():
            for t in range(x.shape[0]):
                xn = m.normalize(x[t])
                cnt = torch.zeros(1, m.n_hidden)
                yv = None
                for _ in range(m.k_sub):
                    yv, st = m._sub_step(xn, st)
                    cnt += st["z"]
                rows.append((st["y"].clone() if feat == "y" else cnt).squeeze(0).numpy())
        Xs.append(np.asarray(rows))
        Ys.append(a)
    return np.concatenate(Xs, 0), np.concatenate(Ys, 0)


def ridge_r2(X, Y, alpha=1.0):
    s = int(0.8 * len(X))
    Xtr, Ytr, Xte, Yte = X[:s], Y[:s], X[s:], Y[s:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ Ytr)
    pred = Xte @ W
    ss_res = ((Yte - pred) ** 2).sum()
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum()
    return 1.0 - ss_res / ss_tot


def bptt_floor(m, eps, epochs, lr, freeze_rec=False):
    rng = np.random.default_rng(0)
    params = [m.W_out] if freeze_rec else list(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    last = float("nan")
    for _ in range(epochs):
        for xs, ys, mk in make_batches(eps, 8, "cpu", rng, 100):
            opt.zero_grad()
            y = m.forward_diff(xs)
            loss = ((y - ys) ** 2 * mk.unsqueeze(2)).sum() / (mk.sum() * m.n_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m.enforce()
            last = float(loss)
    return last


def main():
    eps = load_episodes_h5("dataset/expert_dataset.h5")[:8]
    allo = np.concatenate([o for o, _ in eps], 0)
    om = torch.tensor(allo.mean(0), dtype=torch.float32)
    os_ = torch.tensor(allo.std(0) + 1e-6, dtype=torch.float32)
    base = float(np.mean(np.concatenate([a for _, a in eps], 0) ** 2))
    print(f"zero-output baseline loss = {base:.3f}   ALIF reached BC loss 0.065\n")

    for H in (128, 512):
        m = ResReplicaSNN(45, 12, n_hidden=H, conn="distance", stp=True, het_tau=True,
                          gamma=0.6, w_scale=3.0, seed=0)
        m.obs_mean.copy_(om)
        m.obs_std.copy_(os_)
        Xy, Y = collect(m, eps, "y")
        Xc, _ = collect(m, eps, "count")
        r2y = ridge_r2(Xy, Y)
        r2c = ridge_r2(Xc, Y)
        print(f"H={H}: RIDGE ceiling (frozen features)  filtered-y R2={r2y:.3f}   spike-count R2={r2c:.3f}")

    print()
    m = ResReplicaSNN(45, 12, n_hidden=128, conn="distance", stp=True, het_tau=True,
                      gamma=0.6, w_scale=3.0, seed=0)
    m.obs_mean.copy_(om)
    m.obs_std.copy_(os_)
    l_out = bptt_floor(m, eps, 60, 1e-2, freeze_rec=True)
    print(f"BPTT, W_out only (lr 1e-2):        BC loss = {l_out:.4f}  ({l_out / base:.2f} of baseline)")

    m = ResReplicaSNN(45, 12, n_hidden=128, conn="distance", stp=True, het_tau=True,
                      gamma=0.6, w_scale=3.0, seed=0)
    m.obs_mean.copy_(om)
    m.obs_std.copy_(os_)
    l_all = bptt_floor(m, eps, 60, 1e-3, freeze_rec=False)
    print(f"BPTT, all weights (exact grad):    BC loss = {l_all:.4f}  ({l_all / base:.2f} of baseline)")


if __name__ == "__main__":
    main()
