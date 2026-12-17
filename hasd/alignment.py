"""HASD alignment using unlabeled slide prototypes."""

import math

import torch
from sklearn.cluster import KMeans, MiniBatchKMeans
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def prototypes(patches, k, seed, projection):
    """Cluster frozen ABMIL patch embeddings and average the corresponding UNI vectors."""
    if len(patches) < k:
        raise ValueError(f"Need at least {k} patches per slide, got {len(patches)}")
    if k == 1:
        return patches.mean(0, keepdim=True)
    km = MiniBatchKMeans(n_clusters=k, batch_size=512, max_iter=100,
                         random_state=seed, n_init=1)
    device = next(projection.parameters()).device
    points = projection(patches.to(device)).cpu().numpy()
    ids = km.fit_predict(points)
    if len(set(ids)) < k:
        # A minibatch center can be empty on a slide with very few patches.
        ids = KMeans(n_clusters=k, init=km.cluster_centers_, n_init=1,
                      random_state=seed).fit_predict(points)
    labels = torch.from_numpy(ids).long().to(patches.device)
    count = labels.bincount(minlength=k)
    if count.min() == 0:
        raise ValueError("An empty cluster has no UNI centroid. Try a smaller k.")
    sums = patches.new_zeros(k, patches.shape[1]).index_add_(0, labels, patches)
    return sums / count[:, None]


class Adapter(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return x + self.net(x)


@torch.no_grad()
def sinkhorn(cost, epsilon, tau, iterations, tolerance=None, state=None):
    """Solve balanced or KL-relaxed OT. Convergence uses the two marginal equations."""
    if epsilon <= 0 or iterations < 1 or (tau is not None and tau <= 0):
        raise ValueError("epsilon, iterations and finite tau must be positive")
    a, b = (-math.log(n) for n in cost.shape)
    lam = 0.0 if tau is None else epsilon / tau
    rho = 1 / (1 + lam)
    log_k = -cost / epsilon
    v = state["v"] if state and "v" in state else cost.new_zeros(cost.shape[1])
    step = 0
    while step < iterations:
        # Apply rho to the entire update. Rebuild the kernel in log space to
        # retain small entries that would underflow in exp(-cost / epsilon).
        u = rho * (a - torch.logsumexp(log_k + v[None, :], dim=1))
        v = rho * (b - torch.logsumexp(log_k + u[:, None], dim=0))
        step += 1
        if lam:
            # Remove the slow global scale mode without changing the plan.
            log_r = a + torch.logsumexp(-lam * u.double(), 0)
            log_c = b + torch.logsumexp(-lam * v.double(), 0)
            shift = (log_r - log_c) / (2 * lam)
            u, v = u + shift, v - shift
        if tolerance is None:
            continue
        plan = (log_k + u[:, None] + v[None, :]).exp()
        # At a solution, row masses are exp(a - epsilon * u / tau).
        # Balanced OT has lam = 0 and exactly uniform marginals.
        log_row, log_col = a - lam * u, b - lam * v
        row, col = log_row.exp(), log_col.exp()
        r_err = (plan.sum(1) - row).abs() / row
        c_err = (plan.sum(0) - col).abs() / col
        error = torch.maximum(r_err.amax(), c_err.amax()).item()
        if error <= tolerance:
            if state is not None:
                state.update(v=v, error=error, iterations=step, mass=plan.sum().item())
            return plan
        # Sinkhorn scaling on the recentered kernel. Bound the changes between
        # log-domain updates, then check convergence with the full cost matrix.
        du, dv = torch.zeros_like(u), torch.zeros_like(v)
        if step == iterations:
            break
        block = min(32 if error > .1 else 80, iterations - step - 1)
        omega = 1.5 if error > .1 else 1.8
        for _ in range(block):
            du.lerp_(rho * (log_row - (plan @ dv.exp()).log()), omega).clamp_(-32, 32)
            dv.lerp_(rho * (log_col - (plan.T @ du.exp()).log()), omega).clamp_(-32, 32)
        v = v + dv
        step += block
    if tolerance is not None:
        raise RuntimeError(f"Sinkhorn residual {error:.3g} exceeds {tolerance:g} after {iterations} iterations")
    return (log_k + u[:, None] + v[None, :]).exp()


def marginal_kl(mass):
    """Generalized KL against a uniform probability vector."""
    return torch.special.xlogy(mass, mass * mass.numel()).sum() - mass.sum() + 1


def domain_loss(source, target, epsilon, tau, iterations, tolerance=None, state=None, metric="mse"):
    x, y = source.flatten(0, 1), target.flatten(0, 1)
    if metric == "cosine":
        cost = 1 - F.normalize(x, dim=1) @ F.normalize(y, dim=1).T
    elif metric == "mse":
        cost = torch.cdist(x, y).square() / x.shape[-1]
    else:
        raise ValueError(f"Unknown transport metric: {metric}")
    # Envelope gradient of the optimized transport objective with respect to cost.
    plan = sinkhorn(cost, epsilon, tau, iterations, tolerance, state)
    entropy = torch.special.xlogy(plan, plan).sum() - plan.sum()
    loss = (plan * cost).sum() + epsilon * entropy
    if tau is not None:
        loss = loss + tau * (marginal_kl(plan.sum(1)) + marginal_kl(plan.sum(0)))
    return loss


def slide_loss(source, mapped):
    def gram(x):
        return x @ x.transpose(-2, -1)

    return torch.linalg.matrix_norm(gram(source) - gram(mapped), ord="fro").mean()


def adapt(model, source, target, *, steps, lr, epsilon, tau, iterations, sgir, pacr, metric="mse",
          tolerance=None, diagnostics=None, hidden=256, init="default", schedule="fixed"):
    """Fit T(source) to the unlabeled target with a fixed source ABMIL."""
    model.eval().requires_grad_(False)
    adapter = Adapter(source.shape[-1], hidden).to(source.device)
    if init == "identity":
        nn.init.zeros_(adapter.net[-1].weight)
        nn.init.zeros_(adapter.net[-1].bias)
    elif init != "default":
        raise ValueError(f"Unknown adapter initialization: {init}")
    if schedule not in ("fixed", "cosine"):
        raise ValueError(f"Unknown learning rate schedule: {schedule}")
    state = {} if tolerance is not None else None
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr, weight_decay=1e-4)
    if pacr:
        # Compare attention before and after mapping with the same frozen model.
        with torch.no_grad():
            reference = model.attention(source)
    for step in range(steps):
        if schedule == "cosine":
            optimizer.param_groups[0]["lr"] = lr * (1 + math.cos(math.pi * step / steps)) / 2
        optimizer.zero_grad(set_to_none=True)
        mapped = adapter(source)
        loss = domain_loss(mapped, target, epsilon, tau, iterations, tolerance, state, metric)
        if diagnostics is not None and state:
            diagnostics.append({k: state[k] for k in ("iterations", "error", "mass")})
        if sgir:
            loss = loss + sgir * slide_loss(source, mapped)
        if pacr:
            loss = loss + pacr * F.mse_loss(model.attention(mapped), reference)
        loss.backward()
        optimizer.step()
    return adapter.eval()
