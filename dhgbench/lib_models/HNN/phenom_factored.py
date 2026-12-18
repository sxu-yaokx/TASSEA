"""Equivalent Phenom propagation through sparse incidence factors."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def apply_factors(factors, features):
    left, right, diagonal = factors
    return torch.sparse.mm(left, torch.sparse.mm(right, features)) + diagonal[:, None] * features


def factored_propagation(features, adjacency, degrees, lam0, lam1, alpha, steps):
    inverse = (lam0 * degrees['beta'] + lam1 * degrees['gamma'] + 1.).reciprocal()[:, None]
    initial = features

    def step(value):
        propagated = lam0 * apply_factors(adjacency['beta'], value) + initial
        propagated = propagated + lam1 * apply_factors(adjacency['gamma'], value)
        return F.relu((1. - alpha) * value + alpha * inverse * propagated)

    value = initial
    for _ in range(steps):
        value = checkpoint(step, value, use_reentrant=False) if features.requires_grad else step(value)
    return value
