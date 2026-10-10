import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sim import MujocoEnv, sample_command
from sim.expert_policy import ExpertPolicy
from sim.observation_space import RobotObservationSpace
from snn.res_replica import ResReplicaSNN, load_model, save_model
from snn.data_utils import eval_survival, load_episodes_h5, make_batches, rollout


def _grad_step(model, xs, ys, m, rule, rate_reg, rate_target):
    if rule == "eprop":
        return model.eprop_grads(xs, ys, m, rate_reg=rate_reg, rate_target=rate_target)
    if rule == "ottt":
        return model.ottt_grads(xs, ys, m, rate_reg=rate_reg, rate_target=rate_target)
    if rule == "stdp":
        return model.stdp_grads(xs, ys, m, rate_reg=rate_reg, rate_target=rate_target)
    for p in model.parameters():
        p.grad = None
    y, rate = model.forward_diff(xs, return_rate=True)
    n_valid = m.sum().clamp_min(1.0)
    loss_t = ((y - ys) ** 2 * m.unsqueeze(2)).sum() / (n_valid * model.n_out)
    if rate_reg > 0.0:
        loss_t = loss_t + rate_reg * (rate - rate_target) ** 2
    loss_t.backward()
    return float(loss_t), float(rate)


def train_epochs(model, episodes, opt, device, epochs, batch_size, rng, bptt_max, rule, rate_reg, rate_target, grad_clip=1.0, stage=""):
    last, last_rate = float("nan"), float("nan")
    for ep in range(epochs):
        t0 = time.time()
        total, nb, racc = 0.0, 0, 0.0
        for xs, ys, m in make_batches(episodes, batch_size, device, rng, bptt_max):
            loss, rate = _grad_step(model, xs, ys, m, rule, rate_reg, rate_target)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            model.enforce()
            total += loss
            racc += rate
            nb += 1
        last, last_rate = total / max(nb, 1), racc / max(nb, 1)
        print(f"    {stage}epoch {ep + 1}/{epochs}: loss={last:.4f} rate={last_rate:.3f} "
              f"({nb} batches, {time.time() - t0:.0f}s)", flush=True)
    return last, last_rate


def parse_args():
    root = Path(__file__).parent.parent
    p = argparse.ArgumentParser(description="Reservoir-neuron replica trained by e-prop/OTTT/BPTT + DAgger.")
    p.add_argument("--scene", type=Path, default=root / "assets" / "h12" / "scene_27dof.xml")
    p.add_argument("--policy-dir", type=Path, default=root / "policies" / "expert")
    p.add_argument("--dataset", type=Path, default=root / "dataset" / "expert_dataset.h5")
    p.add_argument("--out-dir", type=Path, default=root / "snn" / "artifacts")
    p.add_argument("--tag", type=str, default="res_replica")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--n-hidden", type=int, default=256)
    p.add_argument("--rule", type=str, default="eprop", choices=["eprop", "ottt", "bptt", "stdp"])
    p.add_argument("--conn", type=str, default="distance", choices=["full", "distance"])
    p.add_argument("--no-stp", action="store_true")
    p.add_argument("--het-tau", action="store_true")
    p.add_argument("--t-ref-ms", type=float, default=2.0)
    p.add_argument("--dt-ms", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.3)
    p.add_argument("--w-scale", type=float, default=1.0)
    p.add_argument("--surr-width", type=float, default=1.0)
    p.add_argument("--obs-clip", type=float, default=5.0)
    p.add_argument("--soft-reset", action="store_true")
    p.add_argument("--w-scale-rec", type=float, default=None)
    p.add_argument("--b-adapt", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--bc-epochs", type=int, default=60)
    p.add_argument("--dagger-epochs", type=int, default=20)
    p.add_argument("--dagger-rounds", type=int, default=8)
    p.add_argument("--episodes-per-round", type=int, default=16)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--episode-length", type=float, default=10.0)
    p.add_argument("--simulation-dt", type=float, default=0.001)
    p.add_argument("--fall-height", type=float, default=0.5)
    p.add_argument("--bptt-max", type=int, default=0)
    p.add_argument("--rate-reg", type=float, default=0.0)
    p.add_argument("--rate-target", type=float, default=0.02)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("cuda requested but not available; falling back to cpu")
        device = "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = MujocoEnv(args.scene, args.simulation_dt, render=False)
    obs_space = RobotObservationSpace(args.policy_dir / "env.yaml", env.joint_names)
    num_steps = round(args.episode_length / obs_space.control_dt)

    episodes = load_episodes_h5(args.dataset)
    all_obs = np.concatenate([o for o, _ in episodes], 0)
    if args.resume is not None:
        model = load_model(args.resume, device=device)
        print(f"resumed from {args.resume}: {model.n_hidden} neurons, k_sub={model.k_sub}")
    else:
        model = ResReplicaSNN(obs_space.observation_dim, obs_space.num_actions, n_hidden=args.n_hidden,
                          dt_ms=args.dt_ms, ctrl_dt_ms=obs_space.control_dt * 1000.0, conn=args.conn,
                          stp=not args.no_stp, gamma=args.gamma, het_tau=args.het_tau,
                          t_ref_ms=args.t_ref_ms, w_scale=args.w_scale,
                          surr_width=args.surr_width, obs_clip=args.obs_clip, soft_reset=args.soft_reset,
                          w_scale_rec=args.w_scale_rec, b_adapt=args.b_adapt, seed=args.seed).to(device)
        with torch.no_grad():
            model.obs_mean.copy_(torch.tensor(all_obs.mean(0), dtype=torch.float32))
            model.obs_std.copy_(torch.tensor(all_obs.std(0) + 1e-6, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    extras = f"conn={args.conn}" + (f"({model.n_layers}layers)" if args.conn == "distance" else "") + ("" if args.no_stp else " +STP") + (" +het-tau" if args.het_tau else "") + (f" +ref{model.n_ref}" if model.n_ref else "")
    print(f"reservoir-neuron replica [rule={args.rule}, {extras}]: {args.n_hidden} neurons "
          f"({model.n_e}E/{model.n_i}I), k_sub={model.k_sub} @ dt={args.dt_ms}ms, {len(episodes)} expert episodes, device={device}")
    if args.bc_epochs > 0:
        print(f"Stage 0: behavioral cloning via {args.rule}")
    loss, srate = train_epochs(model, episodes, opt, device, args.bc_epochs, args.batch_size, rng, args.bptt_max, args.rule, args.rate_reg, args.rate_target, stage="BC ")
    surv = eval_survival(model, obs_space, env, rng, args.eval_episodes, device, args.fall_height, num_steps)
    print(f"  BC done: loss={loss:.4f}  spike_rate={srate:.3f}/step  survival={surv:.0%}")

    expert = ExpertPolicy(args.policy_dir, env.joint_names)
    best = surv
    save_model(args.out_dir / f"{args.tag}_best.pt", model)
    history = [{"round": -1, "loss": loss, "survival": surv}]

    for r in range(args.dagger_rounds):
        t0 = time.time()
        round_survs = []
        for _ in range(args.episodes_per_round):
            command = sample_command(rng, obs_space.command_ranges)
            s, labeled = rollout(model, obs_space, env, command, device, args.fall_height, num_steps, expert=expert)
            round_survs.append(s)
            if labeled is not None:
                episodes.append(labeled)
        loss, srate = train_epochs(model, episodes, opt, device, args.dagger_epochs, args.batch_size, rng, args.bptt_max, args.rule, args.rate_reg, args.rate_target, stage=f"r{r} ")
        surv = eval_survival(model, obs_space, env, rng, args.eval_episodes, device, args.fall_height, num_steps)
        improved = surv > best
        if improved:
            best = surv
            save_model(args.out_dir / f"{args.tag}_best.pt", model)
        save_model(args.out_dir / f"{args.tag}_last.pt", model)
        history.append({"round": r, "rollout_survival": float(np.mean(round_survs)), "loss": loss, "spike_rate": srate, "eval_survival": surv})
        print(f"  DAgger round {r}: rollout={np.mean(round_survs):.0%}  loss={loss:.4f}  rate={srate:.3f}  eval={surv:.0%}  "
              f"best={best:.0%}  n_eps={len(episodes)}  ({time.time() - t0:.0f}s){'  *' if improved else ''}")

    with (args.out_dir / f"{args.tag}_history.json").open("w") as f:
        json.dump({"best_survival": best, "learning_rule": args.rule, "model": "res_replica", "history": history}, f, indent=2)
    env.close()
    print(f"Best survival: {best:.0%}  (checkpoints: {args.tag}_best.pt, {args.tag}_last.pt)")


if __name__ == "__main__":
    main()
