"""Population moments and regularized Gaussian Wasserstein distance."""
import math

import torch
from torch import Tensor


def sym(x: Tensor) -> Tensor:
    return (x + x.transpose(-1, -2)) * 0.5


def tilted_moments(source: Tensor, target: Tensor, directions: Tensor):
    """[N, Da], [N, Db], [K, Da] -> log Z, mean, raw second moment, ESS.

    Softmax is over samples, independently for each direction. All operations
    remain differentiable, including weights and the partition function Z.
    """
    logits = directions @ source.T
    weights = logits.softmax(dim=-1)
    mean = weights @ target
    second = torch.einsum("kn,ni,nj->kij", weights, target, target)
    log_z = logits.logsumexp(dim=-1) - math.log(len(source))
    ess = weights.square().sum(dim=-1).reciprocal()
    return log_z, mean, second, ess


def covariance(mean: Tensor, second: Tensor) -> Tensor:
    return sym(second - mean.unsqueeze(-1) * mean.unsqueeze(-2))


# Reuse the modified upstream FD implementation; no second FD solver.
from .losses import compute_frechet_distance_loss, precompute_sigma_ref_sqrt

psd_sqrt = precompute_sigma_ref_sqrt

def frechet(mean, cov, target_mean, target_cov, eps=1e-4, target_root=None):
    return compute_frechet_distance_loss(
        target_mean, target_cov, mu=mean, sigma=cov,
        sigma_ref_sqrt=target_root, eps=eps, stable=True, preserve_dtype=True,
    )
