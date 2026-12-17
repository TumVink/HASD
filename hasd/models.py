"""Gated ABMIL and task heads adapted from CLAM and PANTHER."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F


class GatedAttention(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(512, 384), nn.Tanh(), nn.Dropout(dropout))
        self.attention_b = nn.Sequential(nn.Linear(512, 384), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_c = nn.Linear(384, 1)

    def forward(self, h):
        scores = self.attention_c(self.attention_a(h) * self.attention_b(h))
        return scores.squeeze(-1).softmax(dim=-1)


class ABMIL(nn.Module):
    def __init__(self, dim, task, dropout):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, 512), nn.ReLU())
        if task == "her2":
            self.mlp.append(nn.Dropout(dropout))
        self.attention_net = GatedAttention(0.25 if dropout else 0.0)
        self.classifier = nn.Linear(512, 2 if task == "her2" else 4)

    def attention(self, x):
        return self.attention_net(self.mlp(x))

    def forward(self, x):
        h = self.mlp(x)
        weights = self.attention_net(h)
        return self.classifier((weights.unsqueeze(-1) * h).sum(-2))


def survival_nll(logits, time_bin, censored, alpha=0.5):
    """Discrete hazards. A censored observation survives through its bin."""
    log_survival = F.logsigmoid(-logits)
    if censored:
        return -(1 - alpha) * log_survival[:time_bin + 1].sum()
    return -log_survival[:time_bin].sum() - F.logsigmoid(logits[time_bin])


def risk(logits):
    return -(1 - logits.sigmoid()).cumprod(-1).sum(-1)


def labels(bags, task):
    if task == "her2":
        return np.array([b.label for b in bags])
    times = [b.time for b in bags if not b.censored]
    if not times:
        raise ValueError("No observed survival events in the training fold")
    edges = np.quantile(times, [0.25, 0.5, 0.75])
    return np.searchsorted(edges, [b.time for b in bags])


def fit_abmil(bags, task, device, *, epochs, lr, weight_decay, dropout, accumulate, cosine_period=None):
    y = labels(bags, task)
    model = ABMIL(bags[0].load().shape[1], task, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cosine_period or epochs)
    for _ in range(epochs):
        order = torch.randperm(len(bags)).tolist()
        for start in range(0, len(order), accumulate):
            group = order[start:start + accumulate]
            optimizer.zero_grad(set_to_none=True)
            for i in group:
                bag = bags[i]
                logits = model(bag.load().to(device))
                if task == "her2":
                    loss = F.cross_entropy(logits, torch.tensor(y[i], device=device))
                else:
                    loss = survival_nll(logits, y[i], bag.censored)
                (loss / len(group)).backward()
            optimizer.step()
        schedule.step()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict_many(model, bags, task, device, adapters):
    """Read each bag once when evaluating several adapter seeds."""
    predictions = []
    for bag in bags:
        x = bag.load().to(device)
        values = []
        for adapter in adapters:
            logits = model(x if adapter is None else adapter(x))
            values.append(logits.softmax(-1)[1] if task == "her2" else risk(logits))
        predictions.append(torch.stack(values))
    return torch.stack(predictions, dim=1).cpu().numpy()


def predict(model, bags, task, device, adapter=None):
    return predict_many(model, bags, task, device, [adapter])[0]


def score(bags, predictions, task):
    if task == "her2":
        return roc_auc_score([b.label for b in bags], predictions)
    # Harrell's C, including an event and censoring at the same time.
    times = np.array([b.time for b in bags])
    censored = np.array([b.censored for b in bags])
    concordant, pairs = 0.0, 0
    for i in np.flatnonzero(~censored):
        later = (times > times[i]) | ((times == times[i]) & censored)
        delta = predictions[i] - predictions[later]
        pairs += len(delta)
        concordant += (delta > 1e-8).sum() + 0.5 * (abs(delta) <= 1e-8).sum()
    if not pairs:
        raise ValueError("No comparable survival pairs")
    return concordant / pairs
