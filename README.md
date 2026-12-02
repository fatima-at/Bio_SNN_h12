# Biologically-plausible spiking control of the H1-2 humanoid

A biophysically-constrained spiking neural network (SNN) is trained by imitation to control a
Unitree H1-2 humanoid in MuJoCo (12 actuated leg joints, 50 Hz control), and four learning
schemes are compared: a **fixed reservoir** (recurrent weights frozen, linear readout only),
**three-factor STDP**, **e-prop**, and **BPTT** as an exact-gradient reference.

Every scheme reads the same 45-dim observation (joint positions/velocities, base orientation and
angular velocity, velocity command, last action) and outputs 12 joint targets driven by a PD
controller. A conventional RL controller (the "expert", shipped as ONNX) provides the imitation
target.

The central question is whether *biologically plausible local* learning can imitate the expert
closely enough to keep the robot balanced, and what makes the difference between success and
failure.

## Results

| Scheme | BC loss | Survival [%] | $e_v$ [m/s] | Rate [Hz] |
|---|---|---|---|---|
| CaT expert | — | 100.0 | 0.09 | — |
| fixed reservoir | 0.112 ± 0.002 | 43.7 ± 4.4 | 1.27 | 10.8 |
| BPTT | 0.065 ± 0.001 | 98.0 ± 3.0 | 0.73 | 10.9 |
| **e-prop** | **0.063 ± 0.002** | **100.0 ± 0.0** | **0.71** | 10.0 |
| 3-factor STDP | 0.724 ± 0.148 | 11.2 ± 1.8 | — | 158.1 |

Survival is the fraction of a 10 s episode completed before a fall, averaged over evaluation
episodes with random commands; ± is across seeds. 

- **e-prop matches BPTT** and reaches expert-level survival on every seed.
- **STDP fails**, and ends up *below* the untrained reservoir: a globally broadcast scalar
  reward damages a network that would have done better left random. Credit must be addressed
  per-neuron.
- e-prop's update aligns with the exact gradient at **cos = 0.998** (`W_rec`).

Known limitation: closed-loop velocity-command tracking remains loose; the networks balance and
imitate the expert's actions but do not follow commanded velocities accurately.

## Model

Current-based LIF, 512 neurons (410 excitatory / 102 inhibitory, Dale's law), separate E/I
exponential synaptic currents, spike-frequency adaptation, absolute refractory period,
heterogeneous membrane time constants (20–300 ms), Tsodyks–Markram short-term plasticity, and
distance-dependent connectivity across 4 layers (~6 % density). Integrated at `dt = 2 ms` with
10 sub-steps per 20 ms control tick.

## Layout

```
sim/          MuJoCo environment, expert policy, observation space
snn/          model (res_replica.py), trainers, gradient check, diagnostics
assets/       H1-2 scene
policies/     expert policy + env.yaml
dataset/      recorded expert episodes (.h5)
results/      per-scheme model.pt + history_seed*.json, and figures/
make_results.py   regenerates every figure and the results table
```

## Setup

```bash
python -m venv venv && ./venv/bin/pip install -r requirements.txt
```

On Windows use `venv\Scripts\pip`. Requires Python >= 3.10, PyTorch, MuJoCo, h5py, matplotlib.

## Record the expert dataset

```bash
python record_expert_dataset.py --num-episodes 50 --episode-length 10.0
```

Writes `dataset/expert_dataset.h5`. Add `--render` to watch it.

## Train

e-prop (the main result), 14 DAgger rounds:

```bash
python -m snn.train_res_replica --rule eprop --n-hidden 512 --het-tau --conn distance --dt-ms 2.0 --t-ref-ms 2.0 --lr 1e-2 --batch-size 16 --w-scale 3.0 --gamma 0.6 --bc-epochs 80 --dagger-epochs 25 --dagger-rounds 14 --episodes-per-round 16 --eval-episodes 12 --seed 0 --tag res_eprop_seed0
```

Swap `--rule` for `bptt` or `stdp`. The fixed-reservoir baseline has its own trainer (the readout
is solved in closed form by ridge regression, which is optimal for a frozen reservoir):

```bash
python -m snn.train_frozen_reservoir --seed 0 --dagger-rounds 14 --episodes-per-round 16 --tag res_frozen_seed0
```

On SLURM, positional args are `DEVICE RULE HIDDEN SEED HET_TAU CONN STP DT_MS T_REF ROUNDS ...`:

```bash
sbatch slurm/train_res_replica.sh cuda eprop 512 0 1 distance 1 2.0 2.0 14 16 "" 1e-2 "" 16 0.6 3.0 80 25 1.0 0
```

Checkpoints and `*_history.json` land in `snn/artifacts/`.

## Verify the gradient

Confirms e-prop descends the true gradient (cosine similarity and magnitude ratio vs BPTT):

```bash
python -m snn.gradcheck_res_replica
```

## Run in MuJoCo

Watch a trained checkpoint, with a viewer:

```bash
python -m snn.run_snn_sim --model results/eprop/model.pt --render --real-time --num-episodes 3
```

Fix the command to (vx, vy, wz) instead of sampling randomly:

```bash
python -m snn.run_snn_sim --model results/eprop/model.pt --render --command 0.5 0.0 0.0
```

Run the ONNX expert as the ceiling baseline:

```bash
python -m snn.run_snn_sim --expert --render
```

## Evaluate

Survival and imitation quality for one or more checkpoints:

```bash
python eval_quality.py --models results/eprop/model.pt results/bptt/model.pt
```

Commanded-vs-achieved velocity (the tracking diagnostic):

```bash
python velocity_diag.py --models results/eprop/model.pt
```
## License

This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.

## Contributors
- Fatima Atwi - Developer
- Olivier Stasse - Supervisor

## Citation
To cite this work in a publication:

```text
@inproceedings{atwi2026controlling,
  title     = {{Controlling the Humanoid Robot H1-2 With a Simulated Biologically Plausible Network}},
  author    = {Atwi, Fatima and Roux, Constant and Bergaud, Christian and Stasse, Olivier},
  booktitle = {2026 IEEE-RAS 25th International Conference on Humanoid Robots (Humanoids)},
  address   = {San Francisco, CA, USA},
  year      = {2026},
  month     = dec,
  url       = {https://hal.science/hal-05860566}
}
```
