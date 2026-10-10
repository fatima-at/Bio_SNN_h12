import torch

from snn.res_replica import ResReplicaSNN


def cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def check(rule, drive=6.0, wscale=3.0, dt_ms=2.0, ctrl_dt_ms=2.0, **kw):
    torch.manual_seed(0)
    m = ResReplicaSNN(n_in=8, n_out=4, n_hidden=40, seed=1, w_scale=wscale,
                      dt_ms=dt_ms, ctrl_dt_ms=ctrl_dt_ms, **kw)
    x = torch.randn(30, 5, 8) * 0.4 + drive
    tgt = torch.randn(30, 5, 4)
    mask = torch.ones(30, 5)

    if rule == "eprop":
        lr, rate = m.eprop_grads(x, tgt, mask)
    else:
        lr, rate = m.ottt_grads(x, tgt, mask)
    g_rule = {n: p.grad.clone() for n, p in m.named_parameters()}

    for p in m.parameters():
        p.grad = None
    y = m.forward_diff(x)
    nv = mask.sum()
    loss = ((y - tgt) ** 2 * mask.unsqueeze(2)).sum() / (nv * m.n_out)
    loss.backward()
    g_bp = {n: p.grad.clone() for n, p in m.named_parameters()}

    print(f"[{rule}] k_sub={m.k_sub}  n_ref={m.n_ref}  rate={rate:.3f}/step  loss_rule={lr:.5f}  loss_bptt={float(loss):.5f}")
    for name in ("W_rec", "W_in", "W_out"):
        r = float(g_rule[name].norm() / (g_bp[name].norm() + 1e-12))
        print(f"     {name:6s} cos = {cos(g_rule[name], g_bp[name]):+.3f}   |rule|/|bptt| = {r:.3f}")


if __name__ == "__main__":
    check("eprop")
    check("ottt")
    check("eprop", stp=False)
    check("eprop", ctrl_dt_ms=4.0)
    check("ottt", ctrl_dt_ms=4.0)
    check("eprop", het_tau=True)
    check("ottt", het_tau=True)
    check("eprop", het_tau=True, ctrl_dt_ms=4.0)
    check("eprop", t_ref_ms=0.0)
    check("eprop", t_ref_ms=6.0)
    check("ottt", t_ref_ms=6.0)
