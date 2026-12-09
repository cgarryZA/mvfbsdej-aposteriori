"""The network that outputs Y, Z and U of a candidate (``Net``), its initialisation from an explicit seed, and its
evaluation on simulated paths as a candidate of the linear, inventory or state-nonlinear model, from NumPy driving
samples."""
import numpy as np
import torch
import torch.nn as nn

from mvfbsdej.linear import model as linear
from mvfbsdej.lqinventory import model as inventory
from mvfbsdej import state_nonlinear as SN
from mvfbsdej.methods import split_sample


class Net(nn.Module):
    """The scalar decoupling network: a small tanh MLP from the inputs (t, x) to the outputs (Y, Z, U), each of
    shape (paths, 1)."""

    def __init__(self, hidden, layers):
        super().__init__()
        seq = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            seq += [nn.Linear(hidden, hidden), nn.Tanh()]
        seq += [nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*seq)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self, t, x):
        tt = torch.full_like(x, float(t))
        out = self.net(torch.cat([tt, x], dim=1))
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]


def initial_net(hidden, layers, seed):
    """The CPU Net(hidden, layers) initialised from the torch CPU generator seeded with the integer seed. The
    generator's state is restored afterwards and no other generator is touched."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return Net(hidden, layers)


def on_device(md, device, dtype=torch.float32):
    """The samples md (NumPy driving data) as tensors of dtype on device: dW and dNc of shape (paths, N) and x0 of
    shape (paths, 1), copies of md's arrays."""
    return split_sample.ModelData(dW=torch.tensor(md.dW, dtype=dtype, device=device),
                                  dNc=torch.tensor(md.dNc, dtype=dtype, device=device),
                                  x0=torch.tensor(md.x0[:, None], dtype=dtype, device=device),
                                  N=md.N, tau=md.tau, params=md.params)


def _increments(x):
    """The pairs (dW_i, dNc_i) of column slices of the tensors of on_device."""
    return ((x.dW[:, i:i + 1], x.dNc[:, i:i + 1]) for i in range(x.N))


def device_of(net):
    """The device of the first parameter of net as it is now, which is where net is evaluated; a network that has been
    moved or newly constructed reports its current device."""
    return next(net.parameters()).device


def pilot_mean(net, md):
    """The particle mean path of X along the samples md under net, as a float64 array of length N + 1, for the scalar
    linear dynamics of mvfbsdej.linear.model. The float32 states are averaged in float64 and the mean is fed back to
    the float32 dynamics. Runs without gradients."""
    x, N = on_device(md, device_of(net)), md.N
    with torch.no_grad():
        return linear.pilot_mean_path(md.params, x.x0, _increments(x), md.tau, lambda i, X: net(i / N, X),
                                      lambda X: X.mean(dtype=torch.float64), lambda m, X: m.to(X.dtype))


def _rollout(candidate_paths, net, md, mX):
    """The Candidate of net along the samples md from the model's candidate_paths, driven by the frozen mean path mX.
    mX is converted to a float32 tensor on net's device; the rollout runs without gradients and the candidate's arrays
    are returned as NumPy arrays."""
    device = device_of(net)
    x, N = on_device(md, device), md.N
    mX = torch.tensor(mX, dtype=torch.float32, device=device)
    with torch.no_grad():
        paths = candidate_paths(md.params, x.x0, mX, _increments(x), md.tau, lambda i, X: net(i / N, X),
                                lambda X: net(1.0, X)[0])
    return split_sample.Candidate(*(torch.cat(L, 1).cpu().numpy() for L in paths))


def rollout(net, md, mX):
    """The Candidate that net defines along the samples md for the scalar linear dynamics of mvfbsdej.linear.model,
    driven by the frozen mean path mX; the conversion of mX, the evaluation without gradients and the NumPy output are
    those of _rollout."""
    return _rollout(linear.candidate_paths, net, md, mX)


def inventory_pilot_means(net, md):
    """The particle mean paths (mX, mY) of X and Y along the samples md under net, as float64 arrays of length N + 1,
    for the inventory dynamics of mvfbsdej.lqinventory.model. The float32 states are averaged in float64 and the
    mean of X is fed back to the float32 dynamics. Runs without gradients."""
    x, N = on_device(md, device_of(net)), md.N
    with torch.no_grad():
        return inventory.pilot_mean_paths(md.params, x.x0, _increments(x), md.tau, lambda i, X: net(i / N, X),
                                          lambda X: net(1.0, X)[0], lambda V: V.mean(dtype=torch.float64),
                                          lambda m, X: m.to(X.dtype))


def inventory_rollout(net, md, mX):
    """The Candidate that net defines along the samples md for the inventory dynamics of mvfbsdej.lqinventory.model,
    driven by the frozen mean path mX; the conversion of mX, the evaluation without gradients and the NumPy output are
    those of _rollout."""
    return _rollout(inventory.candidate_paths, net, md, mX)


def state_nonlinear_rollout(net, md):
    """The Candidate that net defines along the samples md for the dynamics of mvfbsdej.state_nonlinear, as NumPy
    arrays; the rollout runs in float64 when the samples are float64 and in float32 otherwise. Runs without
    gradients."""
    dtype = torch.float64 if md.dW.dtype == np.float64 else torch.float32
    x, N = on_device(md, device_of(net), dtype), md.N
    with torch.no_grad():
        paths = SN.candidate_paths(md.params, x.x0, _increments(x), md.tau, lambda i, X: net(i / N, X),
                                   lambda X: net(1.0, X)[0], torch)
    return split_sample.Candidate(*(torch.cat(L, 1).cpu().numpy() for L in paths))
