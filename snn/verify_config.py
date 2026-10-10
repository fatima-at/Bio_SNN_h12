import argparse
from pathlib import Path

import torch

from snn.res_replica import load_model


def main():
    p = argparse.ArgumentParser(description="Print the architecture actually stored in a replica checkpoint.")
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    kw = ck["kwargs"]
    m = load_model(args.checkpoint)
    nz = int((m.mask > 0).sum())
    dens = nz / (m.n_hidden * (m.n_hidden - 1))

    print(f"\n=== {args.checkpoint.name} ===")
    print(f"model_type        : {ck.get('model_type')}")
    print("\n-- neuron model --")
    print(f"  membrane tau     : {'HETEROGENEOUS %.0f-%.0f ms' % (kw['tau_min_ms'], kw['tau_max_ms']) if kw['het_tau'] else '%.0f ms (uniform)' % kw['tau_m_ms']}")
    print(f"  synaptic tau E/I : {kw['tau_e_ms']:.0f} / {kw['tau_i_ms']:.0f} ms   (separate exponential currents)")
    print(f"  adaptation       : current, tau={kw['tau_a_ms']:.0f} ms, b={kw['b_adapt']}")
    print(f"  refractory       : {kw['t_ref_ms']:.1f} ms  ({m.n_ref} sub-steps)")
    print(f"  reset            : {'SOFT (v -= thr)' if kw.get('soft_reset') else 'HARD (v -> 0)'}")
    print(f"  readout tau      : {kw['tau_out_ms']:.0f} ms (leaky integrator + linear map)")
    print(f"  integration      : dt={kw['dt_ms']}ms, ctrl={kw['ctrl_dt_ms']}ms -> k_sub={m.k_sub}")
    print("\n-- topology --")
    print(f"  neurons          : {m.n_hidden}  ({m.n_e}E / {m.n_i}I, ei_frac={kw['ei_frac']})")
    print(f"  connectivity     : {kw['conn']}, {kw['n_layers']} layers, gap={kw['gap_um']}um")
    print(f"  density / sigma  : {kw['dens']}/mm2 -> {1000.0 / (kw['dens'] ** 0.5):.1f}um spacing, sigma_p={kw['sigma_um']}um")
    print(f"  p within/between : {kw['pw']} / {kw['pb']}   -> realized density {dens:.3f} ({nz} synapses)")
    print(f"  Dale's law       : W_rec >= 0 ({'OK' if float(m.W_rec.min()) >= 0 else 'VIOLATED'}), min={float(m.W_rec.min()):.4f}")
    print(f"  ei_balance init  : {kw.get('ei_balance')}")
    print("\n-- synaptic dynamics --")
    print(f"  STP              : {'ON' if kw['stp'] else 'OFF'}  U={kw['stp_U']}, tau_rec={kw['stp_rec_ms']}ms, tau_fac={kw['stp_fac_ms']}ms")
    print("\n-- training-side --")
    print(f"  surrogate        : gamma={kw['gamma']}, width={kw.get('surr_width')}")
    print(f"  obs clipping     : +/-{kw.get('obs_clip')} sigma")
    print("\n-- NOT present (do not claim) --")
    print("  membrane noise   : absent")
    print("  homeostatic IP   : absent")
    print("  synaptic delays  : absent")
    print()


if __name__ == "__main__":
    main()
