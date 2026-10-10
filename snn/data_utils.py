import numpy as np
import torch

from sim import sample_command


def load_episodes_h5(path):
    import h5py

    eps = []
    with h5py.File(path, "r") as f:
        for name in f["data"]:
            g = f["data"][name]
            eps.append((np.asarray(g["observations"], dtype=np.float32), np.asarray(g["actions"], dtype=np.float32)))
    return eps


def make_batches(episodes, batch_size, device, rng, bptt_max):
    order = rng.permutation(len(episodes))
    for i in range(0, len(episodes), batch_size):
        chunk = [episodes[j] for j in order[i : i + batch_size]]
        t_len = max(o.shape[0] for o, _ in chunk)
        if bptt_max > 0:
            t_len = min(t_len, bptt_max)
        n_in = chunk[0][0].shape[1]
        n_out = chunk[0][1].shape[1]
        xs = torch.zeros(t_len, len(chunk), n_in)
        ys = torch.zeros(t_len, len(chunk), n_out)
        m = torch.zeros(t_len, len(chunk))
        for b, (o, a) in enumerate(chunk):
            t = min(o.shape[0], t_len)
            xs[:t, b] = torch.from_numpy(o[:t])
            ys[:t, b] = torch.from_numpy(a[:t])
            m[:t, b] = 1.0
        yield xs.to(device), ys.to(device), m.to(device)


def rollout(model, obs_space, env, command, device, fall_height, num_steps, expert=None):
    env.reset()
    if expert is not None:
        expert.reset()
    state = model.init_state(1, device)
    counter = 0
    prev = np.zeros(obs_space.num_actions)
    dq_ref = np.zeros_like(obs_space.default_joint_pos)
    obs_seq, lab_seq = [], []
    steps = 0
    for k in range(num_steps):
        rs = env.get_robot_state()
        counter += 1
        qpos = rs["qpos"][obs_space.enabled_joints_idx]
        qvel = rs["qvel"][obs_space.enabled_joints_idx]
        terms = obs_space.compute_terms(qpos, qvel, rs["base_orientation"], rs["base_angular_vel"], prev, command, counter)
        obs = obs_space.flatten_terms(terms)
        x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            o, state = model.step(model.normalize(x), state)
        a_snn = o.squeeze(0).cpu().numpy()
        if expert is not None:
            expert.prev_actions = prev.copy()
            expert.counter = counter - 1
            _, a_exp, _ = expert.step(rs)
            obs_seq.append(obs.astype(np.float32))
            lab_seq.append(np.asarray(a_exp, dtype=np.float32))
        q_whole = obs_space.scale_raw_action(a_snn)
        env.step(obs_space.control_dt, q_whole, dq_ref, obs_space.kps, obs_space.kds)
        prev = a_snn
        steps = k + 1
        if env.get_robot_state()["base_pos"][2] < fall_height:
            break
    survival = steps / num_steps
    if expert is not None and obs_seq:
        return survival, (np.asarray(obs_seq), np.asarray(lab_seq))
    return survival, None


def eval_survival(model, obs_space, env, rng, n, device, fall_height, num_steps):
    model.eval()
    survs = []
    for _ in range(n):
        command = sample_command(rng, obs_space.command_ranges)
        s, _ = rollout(model, obs_space, env, command, device, fall_height, num_steps, expert=None)
        survs.append(s)
    return float(np.mean(survs))
