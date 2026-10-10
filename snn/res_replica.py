from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sim.observation_space import RobotObservationSpace


class SurrogateSpike(torch.autograd.Function):
    gamma = 0.3
    width = 1.0

    @staticmethod
    def forward(ctx, v_shift):
        ctx.save_for_backward(v_shift)
        return (v_shift > 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g * SurrogateSpike.gamma * torch.clamp(1.0 - v.abs() / SurrogateSpike.width, min=0.0)


spike_fn = SurrogateSpike.apply


def _decay(tau_ms, dt_ms):
    return float(np.exp(-dt_ms / tau_ms))


def _dist_mask(n, n_layers, gap_um, dens, sigma_um, pw, pb, jit, seed):
    rng = np.random.default_rng(seed)
    sp = 1000.0 / np.sqrt(dens)
    base = n // n_layers
    cnt = [base] * n_layers
    cnt[-1] += n - base * n_layers
    pos = np.zeros((n, 3))
    lay = np.zeros(n, dtype=np.int64)
    k = 0
    for l, c in enumerate(cnt):
        s = max(int(np.ceil(np.sqrt(c))), 1)
        for j in range(c):
            pos[k] = [(j % s) * sp + rng.normal(0, jit * sp), (j // s) * sp + rng.normal(0, jit * sp), l * gap_um]
            lay[k] = l
            k += 1
    perm = rng.permutation(n)
    pos, lay = pos[perm], lay[perm]
    d2 = ((pos[:, None] - pos[None]) ** 2).sum(-1)
    p = np.where(lay[:, None] == lay[None], pw, pb) * np.exp(-d2 / (2 * sigma_um ** 2))
    m = (rng.random((n, n)) < p).astype(np.float32)
    np.fill_diagonal(m, 0.0)
    return torch.tensor(m), pos, lay


def layer_geometry(n, n_layers=4, gap_um=45.0, dens=1000.0, sigma_um=200.0,
                   pw=0.20, pb=0.0667, jitter=0.3, seed=3):
    _, pos, lay = _dist_mask(n, n_layers, gap_um, dens, sigma_um, pw, pb, jitter, seed)
    return pos, lay


class ResReplicaSNN(nn.Module):
    def __init__(self, n_in, n_out, n_hidden=256, dt_ms=2.0, ctrl_dt_ms=20.0, tau_m_ms=20.0,
                 tau_e_ms=5.0, tau_i_ms=10.0, tau_a_ms=200.0, tau_out_ms=20.0, b_adapt=0.2,
                 ei_frac=0.2, conn="distance", n_layers=4, gap_um=45.0, dens=1000.0, sigma_um=200.0,
                 pw=0.20, pb=0.0667, jitter=0.3, stp=True, stp_U=0.5, stp_rec_ms=500.0,
                 stp_fac_ms=20.0, gamma=0.3, surr_width=1.0, w_scale=1.0, t_ref_ms=2.0, ei_balance=True, obs_clip=5.0, soft_reset=False, w_scale_rec=None,
                 tau_el_ms=200.0, het_tau=False,
                 tau_min_ms=20.0, tau_max_ms=300.0, seed=0):
        super().__init__()
        self.n_in, self.n_out, self.n_hidden = n_in, n_out, n_hidden
        self.n_e = int(round((1 - ei_frac) * n_hidden))
        self.n_i = n_hidden - self.n_e
        self.dt_ms, self.ctrl_dt_ms = dt_ms, ctrl_dt_ms
        self.k_sub = max(1, int(round(ctrl_dt_ms / dt_ms)))
        self.t_ref_ms = t_ref_ms
        self.n_ref = max(0, int(round(t_ref_ms / dt_ms)))
        self.het_tau = het_tau
        if het_tau:
            gt = torch.Generator().manual_seed(seed + 7)
            tau_m = torch.exp(torch.empty(n_hidden).uniform_(float(np.log(tau_min_ms)), float(np.log(tau_max_ms)), generator=gt))
        else:
            tau_m = torch.full((n_hidden,), float(tau_m_ms))
        self.register_buffer("am", torch.exp(-dt_ms / tau_m))
        self.ae = _decay(tau_e_ms, dt_ms)
        self.ai = _decay(tau_i_ms, dt_ms)
        self.aa = _decay(tau_a_ms, dt_ms)
        self.kappa = _decay(tau_out_ms, dt_ms)
        self.b_adapt = b_adapt
        self.gamma = gamma
        self.surr_width = surr_width
        self.ei_balance = ei_balance
        self.obs_clip = obs_clip
        self.soft_reset = soft_reset
        self.w_scale_saved = w_scale
        self.seed_saved = seed
        self.w_scale_rec = w_scale_rec
        self.tau_el_ms = tau_el_ms
        self.a_el = _decay(tau_el_ms, dt_ms)
        self.stp = stp
        self.stp_U = stp_U
        self.stp_df = _decay(stp_fac_ms, dt_ms) if stp_fac_ms > 0 else 0.0
        self.stp_dr = _decay(stp_rec_ms, dt_ms)
        self.conn = conn
        for k, v in dict(tau_m_ms=tau_m_ms, tau_e_ms=tau_e_ms, tau_i_ms=tau_i_ms, tau_a_ms=tau_a_ms,
                         tau_out_ms=tau_out_ms, ei_frac=ei_frac, n_layers=n_layers, gap_um=gap_um,
                         dens=dens, sigma_um=sigma_um, pw=pw, pb=pb, jitter=jitter,
                         stp_rec_ms=stp_rec_ms, stp_fac_ms=stp_fac_ms, tau_min_ms=tau_min_ms,
                         tau_max_ms=tau_max_ms).items():
            setattr(self, k, v)
        SurrogateSpike.gamma = gamma
        SurrogateSpike.width = surr_width

        g = torch.Generator().manual_seed(seed)
        if conn == "distance":
            mask, _, _ = _dist_mask(n_hidden, n_layers, gap_um, dens, sigma_um, pw, pb, jitter, seed + 3)
        else:
            mask = torch.ones(n_hidden, n_hidden)
            mask.fill_diagonal_(0.0)
        self.register_buffer("mask", mask)
        self.W_in = nn.Parameter(torch.randn(n_hidden, n_in, generator=g) / np.sqrt(n_in) * w_scale)
        w_rec0 = torch.rand(n_hidden, n_hidden, generator=g) / np.sqrt(n_hidden) * (w_scale if w_scale_rec is None else w_scale_rec)
        if ei_balance:
            w_rec0[:, self.n_e :] *= self.n_e / max(self.n_i, 1)
        self.W_rec = nn.Parameter(w_rec0)
        self.W_out = nn.Parameter(torch.randn(n_out, n_hidden, generator=g) / np.sqrt(n_hidden) * w_scale)
        self.register_buffer("obs_mean", torch.zeros(n_in))
        self.register_buffer("obs_std", torch.ones(n_in))
        self.enforce()

    def normalize(self, x):
        return torch.clamp((x - self.obs_mean) / self.obs_std, -self.obs_clip, self.obs_clip)

    def enforce(self):
        with torch.no_grad():
            self.W_rec.mul_(self.mask)
            self.W_rec.clamp_(min=0.0)

    def _we_wi(self):
        w = self.W_rec * self.mask
        return w[:, : self.n_e], w[:, self.n_e :]

    def init_state(self, b, dev):
        z = torch.zeros(b, self.n_hidden, device=dev)
        return {"v": torch.zeros_like(z), "Ie": torch.zeros_like(z), "Ii": torch.zeros_like(z),
                "Ia": torch.zeros_like(z), "z": z, "y": torch.zeros(b, self.n_out, device=dev),
                "u": torch.zeros_like(z), "x": torch.ones_like(z), "ref": torch.zeros_like(z)}

    def _apre(self, z, st):
        if not self.stp:
            return z, st
        zd = z.detach()
        u = st["u"] * self.stp_df + self.stp_U * (1 - st["u"] * self.stp_df) * zd
        xx = 1.0 - (1.0 - st["x"]) * self.stp_dr
        rel = u * xx
        st = dict(st)
        st["u"], st["x"] = u, xx - rel * zd
        return (rel.detach() * z), st

    def _sub_step(self, x_norm, st):
        a_pre, st = self._apre(st["z"], st)
        We, Wi = self._we_wi()
        Ie = self.ae * st["Ie"] + a_pre[:, : self.n_e] @ We.t()
        Ii = self.ai * st["Ii"] - a_pre[:, self.n_e :] @ Wi.t()
        Ia = self.aa * st["Ia"] + self.b_adapt * st["z"]
        Is = x_norm @ self.W_in.t()
        drive = (1 - self.am) * (Ie + Ii + Is - Ia)
        v = (self.am * st["v"] + drive - st["z"]) if self.soft_reset else (self.am * st["v"] * (1 - st["z"]) + drive)
        active = (st["ref"] < 0.5).float()
        z = spike_fn(v - 1.0) * active
        ref = torch.where(z.detach() > 0.5, torch.full_like(st["ref"], float(self.n_ref)), torch.clamp(st["ref"] - 1.0, min=0.0))
        y = self.kappa * st["y"] + z @ self.W_out.t()
        n = dict(st)
        n.update({"v": v, "Ie": Ie, "Ii": Ii, "Ia": Ia, "z": z, "y": y, "ref": ref})
        return y, n

    def step(self, x_norm, st):
        y = None
        for _ in range(self.k_sub):
            y, st = self._sub_step(x_norm, st)
        return y, st

    def forward_diff(self, x_seq, st=None, return_rate=False):
        t_len, b, _ = x_seq.shape
        st = st or self.init_state(b, x_seq.device)
        outs, rate = [], x_seq.new_zeros(())
        for t in range(t_len):
            xn = self.normalize(x_seq[t])
            for _ in range(self.k_sub):
                y, st = self._sub_step(xn, st)
                rate = rate + st["z"].mean()
            outs.append(y)
        ys = torch.stack(outs, 0)
        return (ys, rate / (t_len * self.k_sub)) if return_rate else ys

    @torch.no_grad()
    def _grads(self, x_seq, target, mask_t, rate_reg, rate_target, rule):
        t_len, b, _ = x_seq.shape
        dev = x_seq.device
        H, ne, ni, nin, nout = self.n_hidden, self.n_e, self.n_i, self.n_in, self.n_out
        v = torch.zeros(b, H, device=dev)
        Ie = torch.zeros(b, H, device=dev)
        Ii = torch.zeros(b, H, device=dev)
        Ia = torch.zeros(b, H, device=dev)
        z = torch.zeros(b, H, device=dev)
        y = torch.zeros(b, nout, device=dev)
        u = torch.zeros(b, H, device=dev)
        xx = torch.ones(b, H, device=dev)
        ref = torch.zeros(b, H, device=dev)
        psi_p = torch.zeros(b, H, device=dev)
        We, Wi = self._we_wi()

        pe = torch.zeros(b, ne, device=dev)
        pi = torch.zeros(b, ni, device=dev)
        pin = torch.zeros(b, nin, device=dev)
        if rule == "eprop":
            evE = torch.zeros(b, H, ne, device=dev)
            eaE = torch.zeros(b, H, ne, device=dev)
            ebE = torch.zeros(b, H, ne, device=dev)
            evI = torch.zeros(b, H, ni, device=dev)
            eaI = torch.zeros(b, H, ni, device=dev)
            ebI = torch.zeros(b, H, ni, device=dev)
            evN = torch.zeros(b, H, nin, device=dev)
            eaN = torch.zeros(b, H, nin, device=dev)
            ebN = torch.zeros(b, H, nin, device=dev)
        elif rule == "stdp":
            elE = torch.zeros(b, H, ne, device=dev)
            elI = torch.zeros(b, H, ni, device=dev)
            elN = torch.zeros(b, H, nin, device=dev)
            rbar = torch.zeros(b, device=dev)
            seen = 0
        else:
            heE = torch.zeros(b, ne, device=dev)
            heI = torch.zeros(b, ni, device=dev)
            heN = torch.zeros(b, nin, device=dev)
        zbar = torch.zeros(b, H, device=dev)
        gWe = torch.zeros(H, ne, device=dev)
        gWi = torch.zeros(H, ni, device=dev)
        gWin = torch.zeros(H, nin, device=dev)
        gWout = torch.zeros(nout, H, device=dev)
        Se = torch.zeros(H, ne, device=dev)
        Si = torch.zeros(H, ni, device=dev)
        Sin = torch.zeros(H, nin, device=dev)
        zcount = torch.zeros(H, device=dev)
        nv = mask_t.sum().clamp_min(1.0)
        loss = 0.0
        am, ae, ai, aa, kp = self.am, self.ae, self.ai, self.aa, self.kappa
        am_j = am.view(1, -1, 1)
        am_bar = float(am.mean())

        for t in range(t_len):
            xn = self.normalize(x_seq[t])
            for s in range(self.k_sub):
                if self.stp:
                    u = u * self.stp_df + self.stp_U * (1 - u * self.stp_df) * z
                    xx = 1.0 - (1.0 - xx) * self.stp_dr
                    rel = u * xx
                    a_pre = rel * z
                    xx = xx - rel * z
                else:
                    a_pre = z
                aE, aI = a_pre[:, :ne], a_pre[:, ne:]
                Ie = ae * Ie + aE @ We.t()
                Ii = ai * Ii - aI @ Wi.t()
                Ia = aa * Ia + self.b_adapt * z
                Is = xn @ self.W_in.t()
                drive = (1 - am) * (Ie + Ii + Is - Ia)
                v = (am * v + drive - z) if self.soft_reset else (am * v * (1 - z) + drive)
                active = (ref < 0.5).float()
                z_new = (v > 1.0).float() * active
                psi = self.gamma * torch.clamp(1.0 - (v - 1.0).abs() / self.surr_width, min=0.0) * active
                ref = torch.where(z_new > 0.5, torch.full_like(ref, float(self.n_ref)), torch.clamp(ref - 1.0, min=0.0))

                pe = ae * pe + aE
                pi = ai * pi + aI
                pin = xn
                zbar = kp * zbar + z_new
                y = kp * y + z_new @ self.W_out.t()

                if rule == "eprop":
                    eaE = aa * eaE + self.b_adapt * psi_p.unsqueeze(2) * evE
                    eaI = aa * eaI + self.b_adapt * psi_p.unsqueeze(2) * evI
                    eaN = aa * eaN + self.b_adapt * psi_p.unsqueeze(2) * evN
                    rz = 1.0 if self.soft_reset else (1 - z.unsqueeze(2))
                    evE = am_j * evE * rz + (1 - am_j) * (pe.unsqueeze(1) - eaE)
                    evI = am_j * evI * rz + (1 - am_j) * (-pi.unsqueeze(1) - eaI)
                    evN = am_j * evN * rz + (1 - am_j) * (pin.unsqueeze(1) - eaN)
                    deE = psi.unsqueeze(2) * evE
                    deI = psi.unsqueeze(2) * evI
                    deN = psi.unsqueeze(2) * evN
                    ebE = kp * ebE + deE
                    ebI = kp * ebI + deI
                    ebN = kp * ebN + deN
                    Se += deE.sum(0)
                    Si += deI.sum(0)
                    Sin += deN.sum(0)
                elif rule == "stdp":
                    ael = self.a_el
                    elE = ael * elE + z_new.unsqueeze(2) * pe.unsqueeze(1)
                    elI = ael * elI + z_new.unsqueeze(2) * pi.unsqueeze(1)
                    elN = ael * elN + z_new.unsqueeze(2) * pin.unsqueeze(1)
                else:
                    heE = am_bar * heE + (1 - am_bar) * pe
                    heI = am_bar * heI + (1 - am_bar) * pi
                    heN = am_bar * heN + (1 - am_bar) * pin
                    Se += torch.einsum("bj,bi->ji", psi, heE)
                    Si -= torch.einsum("bj,bi->ji", psi, heI)
                    Sin += torch.einsum("bj,bi->ji", psi, heN)

                zcount += z_new.sum(0)
                psi_p = psi
                z = z_new

                if s == self.k_sub - 1:
                    err = (2.0 / (nv * nout)) * (y - target[t]) * mask_t[t].unsqueeze(1)
                    loss += float(((y - target[t]) ** 2 * mask_t[t].unsqueeze(1)).sum() / (nv * nout))
                    L = err @ self.W_out
                    gWout += torch.einsum("bk,bj->kj", err, zbar)
                    if rule == "eprop":
                        gWe += torch.einsum("bj,bji->ji", L, ebE)
                        gWi += torch.einsum("bj,bji->ji", L, ebI)
                        gWin += torch.einsum("bj,bji->ji", L, ebN)
                    elif rule == "stdp":
                        rew = -((y - target[t]) ** 2).mean(1) * mask_t[t]
                        mod = rew - rbar
                        seen += 1
                        rbar = rbar + (rew - rbar) / max(seen, 1) if seen < 20 else rbar + 0.05 * (rew - rbar)
                        md = mod.view(b, 1, 1)
                        gWe -= (md * elE).sum(0)
                        gWi -= (md * elI).sum(0)
                        gWin -= (md * elN).sum(0)
                    else:
                        Lp = psi * L
                        gWe += torch.einsum("bj,bi->ji", Lp, heE)
                        gWi -= torch.einsum("bj,bi->ji", Lp, heI)
                        gWin += torch.einsum("bj,bi->ji", Lp, heN)

        if rate_reg > 0.0:
            f = zcount / (nv * self.k_sub)
            lreg = (rate_reg * (f - rate_target)).view(H, 1)
            gWe += lreg * Se
            gWi += lreg * Si
            gWin += lreg * Sin
        gW_rec = torch.zeros(H, H, device=dev)
        gW_rec[:, :ne] = gWe
        gW_rec[:, ne:] = gWi
        gW_rec = gW_rec * self.mask
        rate = float(zcount.sum() / (nv * self.k_sub * H))
        return loss, rate, gW_rec, gWin, gWout

    @torch.no_grad()
    def eprop_grads(self, x, tgt, m, rate_reg=0.0, rate_target=0.1):
        loss, rate, gr, gin, gout = self._grads(x, tgt, m, rate_reg, rate_target, "eprop")
        self.W_rec.grad, self.W_in.grad, self.W_out.grad = gr, gin, gout
        return loss, rate

    @torch.no_grad()
    def ottt_grads(self, x, tgt, m, rate_reg=0.0, rate_target=0.1):
        loss, rate, gr, gin, gout = self._grads(x, tgt, m, rate_reg, rate_target, "ottt")
        self.W_rec.grad, self.W_in.grad, self.W_out.grad = gr, gin, gout
        return loss, rate

    @torch.no_grad()
    def stdp_grads(self, x, tgt, m, rate_reg=0.0, rate_target=0.1):
        loss, rate, gr, gin, gout = self._grads(x, tgt, m, rate_reg, rate_target, "stdp")
        self.W_rec.grad, self.W_in.grad, self.W_out.grad = gr, gin, gout
        return loss, rate


def save_model(path, model):
    torch.save({"model_type": "res_replica", "state_dict": model.state_dict(), "kwargs": {
        "n_in": model.n_in, "n_out": model.n_out, "n_hidden": model.n_hidden, "dt_ms": model.dt_ms,
        "ctrl_dt_ms": model.ctrl_dt_ms, "tau_m_ms": model.tau_m_ms, "tau_e_ms": model.tau_e_ms,
        "tau_i_ms": model.tau_i_ms, "tau_a_ms": model.tau_a_ms, "tau_out_ms": model.tau_out_ms,
        "b_adapt": model.b_adapt, "ei_frac": model.ei_frac, "conn": model.conn, "n_layers": model.n_layers,
        "gap_um": model.gap_um, "dens": model.dens, "sigma_um": model.sigma_um, "pw": model.pw,
        "pb": model.pb, "jitter": model.jitter, "stp": model.stp, "stp_U": model.stp_U,
        "stp_rec_ms": model.stp_rec_ms, "stp_fac_ms": model.stp_fac_ms, "gamma": model.gamma,
        "t_ref_ms": model.t_ref_ms, "surr_width": model.surr_width, "ei_balance": model.ei_balance,
        "w_scale": model.w_scale_saved, "seed": model.seed_saved, "obs_clip": model.obs_clip, "soft_reset": model.soft_reset,
        "w_scale_rec": model.w_scale_rec, "tau_el_ms": model.tau_el_ms, "het_tau": model.het_tau, "tau_min_ms": model.tau_min_ms,
        "tau_max_ms": model.tau_max_ms,
    }}, path)


def load_model(path, device="cpu"):
    c = torch.load(path, map_location=device)
    model = ResReplicaSNN(**c["kwargs"])
    model.load_state_dict(c["state_dict"])
    return model.to(device)


class ResReplicaPolicy:
    def __init__(self, policy_dir, joint_names, model_path, device="cpu", verbose=True):
        self.obs_space = RobotObservationSpace(Path(policy_dir) / "env.yaml", joint_names)
        self.control_dt = self.obs_space.control_dt
        self.command_ranges = self.obs_space.command_ranges
        self.default_joint_pos = self.obs_space.default_joint_pos
        self.enabled_joints_idx = self.obs_space.enabled_joints_idx
        self.kps = self.obs_space.kps
        self.kds = self.obs_space.kds
        self.num_actions = self.obs_space.num_actions
        self.device = device
        self.model = load_model(model_path, device=device).eval()
        self.command = np.zeros(3)
        self.counter = 0
        self.prev_actions = np.zeros(self.num_actions)
        self.state = None
        if verbose:
            print(f"ResReplicaPolicy ready: {self.model.n_hidden} reservoir neurons, "
                  f"k_sub={self.model.k_sub} (dt={self.model.dt_ms}ms), conn={self.model.conn}, "
                  f"stp={self.model.stp}, device={device}")

    def set_command(self, command):
        self.command = command

    def reset(self):
        self.counter = 0
        self.prev_actions = np.zeros(self.num_actions)
        self.state = self.model.init_state(1, self.device)

    @torch.no_grad()
    def step(self, full_state):
        self.counter += 1
        qpos = full_state["qpos"][self.enabled_joints_idx]
        qvel = full_state["qvel"][self.enabled_joints_idx]
        terms = self.obs_space.compute_terms(
            qpos, qvel, full_state["base_orientation"], full_state["base_angular_vel"],
            self.prev_actions, self.command, self.counter,
        )
        obs = self.obs_space.flatten_terms(terms)
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        y, self.state = self.model.step(self.model.normalize(x), self.state)
        raw_action = y.squeeze(0).cpu().numpy()
        self.prev_actions = raw_action
        q_whole = self.obs_space.scale_raw_action(raw_action)
        return obs, raw_action, q_whole
