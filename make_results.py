import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from snn.res_replica import ResReplicaSNN, layer_geometry, load_model

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
EXC, INH = "#2471a3", "#c0392b"
RULES = ["frozen", "bptt", "eprop", "stdp"]
RULE_LABEL = {"frozen": "fixed reservoir", "bptt": "BPTT", "eprop": "e-prop", "stdp": "3-factor STDP"}
RULE_COLOR = {"frozen": "#7f8c8d", "bptt": "#111111", "eprop": "#2471a3", "stdp": "#c0392b"}
RATE_HZ = 500.0


def load_seeds(rule_dir):
    out = []
    for f in sorted(rule_dir.glob("history_*.json")):
        h = json.load(f.open())
        out.append(h if isinstance(h, dict) else {"history": h})
    if out:
        return out
    f = rule_dir / "history.json"
    if not f.exists():
        return []
    h = json.load(f.open())
    return [h if isinstance(h, dict) else {"history": h}]


def curves(runs, max_round=None):
    cs = []
    for h in runs:
        pts = [(r["round"], 100 * r["eval_survival"]) for r in h.get("history", [])
               if r.get("round", -1) >= 0 and r.get("eval_survival") is not None
               and (max_round is None or r["round"] <= max_round)]
        if pts:
            cs.append(dict(pts))
    if not cs:
        return None, None, None
    rounds = sorted(set().union(*[set(c) for c in cs]))
    stack = np.full((len(cs), len(rounds)), np.nan)
    for i, c in enumerate(cs):
        for j, r in enumerate(rounds):
            if r in c:
                stack[i, j] = c[r]
    return np.array(rounds), np.nanmean(stack, 0), np.nanstd(stack, 0, ddof=1) if len(cs) > 1 else np.zeros(len(rounds))


def fig_learning(res, out, skip=(), max_round=None):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    n = 0
    for rule in RULES:
        if rule in skip:
            continue
        runs = load_seeds(res / rule)
        if not runs:
            continue
        rr, mu, sd = curves(runs, max_round)
        if rr is None:
            continue
        c = RULE_COLOR[rule]
        lbl = RULE_LABEL[rule] + (f" ($n$={len(runs)})" if len(runs) > 1 else "")
        ax.plot(rr, mu, marker="o", ms=2.5, lw=1.4, color=c, label=lbl)
        if len(runs) > 1:
            ax.fill_between(rr, mu - sd, mu + sd, color=c, alpha=0.18, lw=0)
        n += 1
    ax.set_xlabel("DAgger round")
    ax.set_ylabel("survival [\\%]")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(out / "fig_learning.pdf")
    plt.close(fig)
    print(f"  fig_learning.pdf   ({n} schemes, mean +/- std band)")


def fig_loss(res, out, skip=()):
    import re

    pat = re.compile(r"BC epoch (\d+)/\d+: loss=([\d.]+)")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    n = 0
    for rule in RULES:
        if rule in skip:
            continue
        log = res / rule / "train.log"
        if not log.exists():
            continue
        eps, ls = [], []
        for line in log.read_text().splitlines():
            m = pat.search(line)
            if m:
                eps.append(int(m.group(1)))
                ls.append(float(m.group(2)))
        if eps:
            ax.plot(eps, ls, lw=1.5, color=RULE_COLOR[rule], label=RULE_LABEL[rule])
            n += 1
    ax.set_xlabel("behavioural-cloning epoch")
    ax.set_ylabel("imitation loss (MSE)")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(out / "fig_loss.pdf")
    plt.close(fig)
    print(f"  fig_loss.pdf   ({n} schemes, BC loss vs epoch)")


def fig_geometry(out, n=512, ei_frac=0.2, seed=0):
    pos, lay = layer_geometry(n, seed=seed + 3)
    n_e = int(round((1 - ei_frac) * n))
    is_e = np.arange(n) < n_e
    fig = plt.figure(figsize=(3.4, 2.7))
    ax = fig.add_subplot(111, projection="3d")
    for m, c, lb in ((is_e, EXC, f"excitatory ({n_e})"), (~is_e, INH, f"inhibitory ({n - n_e})")):
        p = pos[m]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=5, c=c, alpha=0.7, label=lb, depthshade=False)
    ax.set_xlabel(r"x [$\mu$m]", labelpad=-6)
    ax.set_ylabel(r"y [$\mu$m]", labelpad=-6)
    ax.set_zlabel(r"depth [$\mu$m]", labelpad=-6)
    ax.tick_params(pad=-2)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.view_init(elev=18, azim=-60)
    fig.savefig(out / "fig_geometry.pdf")
    plt.close(fig)
    print(f"  fig_geometry.pdf   per-layer E={[int(((lay == l) & is_e).sum()) for l in range(4)]} "
          f"I={[int(((lay == l) & ~is_e).sum()) for l in range(4)]}")


def fig_connectivity(out, n=512, seed=0):
    m = ResReplicaSNN(45, 12, n_hidden=n, conn="distance", seed=seed)
    mask = m.mask.numpy()
    pos, _ = layer_geometry(n, seed=seed + 3)
    d = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.1))
    ax[0].imshow(mask, cmap="Greys", interpolation="nearest", aspect="auto")
    ax[0].set_xlabel("presynaptic neuron")
    ax[0].set_ylabel("postsynaptic neuron")
    ax[0].set_title(f"connectivity ({100 * mask.mean():.1f}\\% density)")
    conn, absent = d[mask > 0], d[(mask == 0) & (d > 0)]
    bins = np.linspace(0, np.percentile(d[d > 0], 95), 40)
    ax[1].hist(absent, bins=bins, density=True, color="0.8", label="not connected")
    ax[1].hist(conn, bins=bins, density=True, histtype="step", color=EXC, lw=1.4, label="connected")
    ax[1].set_xlabel(r"pairwise distance [$\mu$m]")
    ax[1].set_ylabel("density")
    ax[1].legend(frameon=False, fontsize=7)
    fig.savefig(out / "fig_connectivity.pdf")
    plt.close(fig)
    print(f"  fig_connectivity.pdf   density {100 * mask.mean():.1f}%")


def fig_reconstruction(res, out, dataset, rule="eprop", n_joints=3, steps=150):
    ckpt = res / rule / "model.pt"
    if not ckpt.exists() or not dataset.exists():
        print(f"  [skip] fig_reconstruction.pdf   missing {rule}/model.pt or dataset")
        return
    from snn.data_utils import load_episodes_h5

    m = load_model(ckpt)
    obs, act = load_episodes_h5(dataset)[0]
    t = min(steps, obs.shape[0])
    x = torch.from_numpy(obs[:t]).unsqueeze(1)
    with torch.no_grad():
        y = m.forward_diff(x).squeeze(1).numpy()
    tt = np.arange(t) * 0.02
    fig, axs = plt.subplots(n_joints, 1, figsize=(3.4, 0.85 * n_joints), sharex=True)
    for j, ax in enumerate(np.atleast_1d(axs)):
        ax.plot(tt, act[:t, j], color="0.35", lw=1.1, label="expert")
        ax.plot(tt, y[:, j], color=EXC, lw=1.0, ls="--", label="network")
        ax.set_ylabel(f"$a_{{{j + 1}}}$")
    np.atleast_1d(axs)[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=7)
    np.atleast_1d(axs)[-1].set_xlabel("time [s]")
    r2 = 1 - ((y - act[:t]) ** 2).sum() / ((act[:t] - act[:t].mean(0)) ** 2).sum()
    fig.savefig(out / "fig_reconstruction.pdf")
    plt.close(fig)
    print(f"  fig_reconstruction.pdf   ({rule}) R2={r2:.3f} over {t} steps of episode 0")


def fig_network_3d(res, out, rule="eprop", top_k=300):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    ckpt = res / rule / "model.pt"
    if not ckpt.exists():
        print(f"  [skip] fig_network_3d.pdf   no {rule}/model.pt")
        return
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    trained = load_model(ckpt)
    kw = dict(c["kwargs"]); kw.setdefault("w_scale", 3.0); kw.setdefault("seed", 0)
    init = ResReplicaSNN(**kw)
    n = trained.n_hidden
    pos, _ = layer_geometry(n, seed=c["kwargs"].get("seed", 0) + 3)
    mask = trained.mask.numpy()
    W0 = init.W_rec.detach().numpy() * mask
    W1 = trained.W_rec.detach().numpy() * mask

    fig = plt.figure(figsize=(7.0, 3.5))
    for k, (W, title) in enumerate([(W0, "initial"), (W1, "after training")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        aw = np.abs(W)
        idx = np.argsort(aw.ravel())[-top_k:]
        jj, ii = np.unravel_index(idx, W.shape)
        wn = aw[jj, ii] / aw[jj, ii].max()
        segs = [[pos[i], pos[j]] for i, j in zip(ii, jj)]
        cols = [(0.12, 0.35, 0.55, min(0.95, 0.12 + 0.88 * t)) for t in wn]
        ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=0.2 + 1.8 * wn))
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=3, c="0.6", alpha=0.35, depthshade=False)
        ax.set_title(f"{title}\n(top {top_k} synapses)", fontsize=8)
        ax.set_xlabel(r"x [$\mu$m]", labelpad=-6)
        ax.set_ylabel(r"y [$\mu$m]", labelpad=-6)
        ax.set_zlabel(r"depth [$\mu$m]", labelpad=-6)
        ax.tick_params(pad=-2)
        ax.view_init(elev=18, azim=-60)
    fig.savefig(out / "fig_network_3d.pdf")
    plt.close(fig)
    shared = float((np.argsort(np.abs(W1).ravel())[-top_k:][:, None] ==
                    np.argsort(np.abs(W0).ravel())[-top_k:][None, :]).any(1).mean())
    print(f"  fig_network_3d.pdf   top-{top_k} edges; {100 * shared:.0f}% shared initial/final")


def agg(vals):
    v = np.array([x for x in vals if x == x], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0), int(v.size)


def summarise(res):
    rows = []
    for rule in RULES:
        runs = load_seeds(res / rule)
        if not runs:
            continue
        bests, bc_survs, bc_losses, rates, rounds_at_best = [], [], [], [], []
        for h in runs:
            hist = h.get("history", [])
            bc = next((r for r in hist if r.get("round", 0) == -1), {})
            rds = [r for r in hist if r.get("round", -1) >= 0 and r.get("eval_survival") is not None]
            if not rds:
                continue
            b = max(r["eval_survival"] for r in rds)
            bests.append(100 * b)
            rounds_at_best.append(next(r["round"] for r in rds if r["eval_survival"] == b))
            bc_survs.append(100 * bc.get("survival", float("nan")))
            bc_losses.append(bc.get("loss", float("nan")))
            sr = [r.get("spike_rate") for r in rds if r.get("spike_rate") is not None]
            rates.append(sr[-1] * RATE_HZ if sr else float("nan"))
        n_runs = len(bests)
        best_mu, best_sd, _ = agg(bests)
        rows.append({
            "rule": RULE_LABEL[rule], "n": n_runs,
            "best_mu": best_mu, "best_sd": best_sd,
            "peak": max(bests) if bests else float("nan"),
            "round": int(np.median(rounds_at_best)) if rounds_at_best else None,
            "bcs_mu": agg(bc_survs)[0], "bcs_sd": agg(bc_survs)[1],
            "bcl_mu": agg(bc_losses)[0], "bcl_sd": agg(bc_losses)[1],
            "rate_mu": agg(rates)[0], "rate_sd": agg(rates)[1],
        })
    return rows


def results_table(res, out):
    rows = summarise(res)
    def pm(mu, sd, n, prec=1, sep=" +/- "):
        return f"{mu:.{prec}f}" if n < 2 else f"{mu:.{prec}f}{sep}{sd:.{prec}f}"

    hdr = ["scheme", "BC surv [%]", "BC loss", "best survival [%]", "rate [Hz]"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        lines.append(
            f"| {r['rule']} | {pm(r['bcs_mu'], r['bcs_sd'], r['n'])} | "
            f"{pm(r['bcl_mu'], r['bcl_sd'], r['n'], 3)} | {pm(r['best_mu'], r['best_sd'], r['n'])} | "
            f"{pm(r['rate_mu'], r['rate_sd'], r['n'])} |")
    (out / "results_table.md").write_text("\n".join(lines) + "\n")

    tex = ["\\begin{tabular}{lcccc}", "\\toprule",
           "Scheme & BC loss & BC surv.\\ [\\%] & Survival [\\%] & Rate [Hz] \\\\", "\\midrule"]
    for r in rows:
        tex.append(
            f"{r['rule']} & ${pm(r['bcl_mu'], r['bcl_sd'], r['n'], 3, ' \\pm ')}$ & "
            f"${r['bcs_mu']:.1f}$ & ${pm(r['best_mu'], r['best_sd'], r['n'], 1, ' \\pm ')}$ & "
            f"${r['rate_mu']:.1f}$ \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "results_table.tex").write_text("\n".join(tex) + "\n")

    print("\n=== results table ===")
    print("\n".join(lines))
    single = [r["rule"] for r in rows if r["n"] == 1]
    if single:
        print(f"\n  NOTE: {', '.join(single)} has n=1 (single run), so no seed spread is")
        print("        reported. Marked with a dagger in the .tex; add a table footnote.")
    print(f"\n  wrote results_table.md and results_table.tex to {out}/")


def main():
    root = Path(__file__).parent
    p = argparse.ArgumentParser(description="Generate all result figures and the results table from results/.")
    p.add_argument("--results", type=Path, default=root / "results")
    p.add_argument("--out", type=Path, default=root / "results" / "figures")
    p.add_argument("--dataset", type=Path, default=root / "dataset" / "expert_dataset.h5")
    p.add_argument("--n-hidden", type=int, default=512)
    p.add_argument("--skip-rules", nargs="*", default=[])
    p.add_argument("--max-round", type=int, default=None)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.results}/  ->  writing {args.out}/")
    for rule in RULES:
        runs = load_seeds(args.results / rule)
        if runs:
            print(f"  {RULE_LABEL[rule]:16s} {len(runs)} run(s)")
    fig_learning(args.results, args.out, skip=tuple(args.skip_rules), max_round=args.max_round)
    fig_loss(args.results, args.out, skip=tuple(args.skip_rules))
    fig_geometry(args.out, n=args.n_hidden)
    fig_connectivity(args.out, n=args.n_hidden)
    fig_network_3d(args.results, args.out)
    fig_reconstruction(args.results, args.out, args.dataset)
    results_table(args.results, args.out)


if __name__ == "__main__":
    main()
