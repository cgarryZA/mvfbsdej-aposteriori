"""Training of the neural cohorts and the checkpoint files they are saved to and loaded from."""
import os

import numpy as np
import torch

from mvfbsdej.methods.neural import Net, initial_net

from . import seeds
from .rowchecks import checkpoint_name


def train_and_checkpoint(adapter, x0_mean, nu, seed, budgets, ckpt_dir, device):
    """Train a Net(adapter.hidden, adapter.layers) with Adam(lr=adapter.lr) on adapter.training_loss and save it at
    every budget as <ckpt_dir>/<budget>_<seed>.pt; returns {budget: path}.

    Checkpoint K is the net after K Adam steps (K = 0 is the initial net). Each step draws a batch of adapter.batch
    paths: x0 with mean x0_mean and standard deviation adapter.p["x0_std"], Brownian increments on the step
    adapter.tau and compensated Poisson increments of intensity nu.

    The initial net and the minibatch generator are seeded by seeds.init_seed and seeds.training_batch_seed; the
    caller's global torch generators are left as they were."""
    p, N, tau, batch = adapter.p, adapter.N, adapter.tau, adapter.batch
    net = initial_net(adapter.hidden, adapter.layers, seeds.init_seed(seed)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=adapter.lr)
    gen = torch.Generator(device=device).manual_seed(seeds.training_batch_seed(seed, device))
    rate = torch.full((batch, N), nu * tau, device=device)
    last, cells = max(budgets), {}
    for step in range(last + 1):
        if step in budgets:
            path = os.path.join(ckpt_dir, checkpoint_name(step, seed))
            torch.save({"state_dict": net.state_dict(), "budget": step, "train_seed": seed,
                        "hidden": adapter.hidden, "layers": adapter.layers, "cohort": adapter.name}, path)
            cells[step] = path
        if step < last:
            x0 = x0_mean + p["x0_std"] * torch.randn(batch, 1, generator=gen, device=device)
            dW = torch.randn(batch, N, generator=gen, device=device) * np.sqrt(tau)
            dNc = torch.poisson(rate, generator=gen) - nu * tau
            value = adapter.training_loss(net, p, N, tau, x0, dW, dNc)
            opt.zero_grad()
            value.backward()
            opt.step()
    return cells


def net_from_checkpoint(ck, device, *, hidden, layers):
    """The evaluation-mode Net of a checkpoint payload written by train_and_checkpoint, after checking that it stores
    the architecture (hidden, layers) of the loading adapter."""
    if (ck.get("hidden"), ck.get("layers")) != (hidden, layers):
        raise ValueError(f"checkpoint stores hidden={ck.get('hidden')!r}, layers={ck.get('layers')!r}, but the "
                         f"adapter has hidden={hidden!r}, layers={layers!r}")
    with torch.random.fork_rng(devices=[]):         # the throwaway initial weights must not consume the caller's draws
        net = Net(hidden, layers)
    net = net.to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net
