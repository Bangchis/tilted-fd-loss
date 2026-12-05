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


@torch.no_grad()
def psd_sqrt(matrix: Tensor) -> Tensor:
    values, vectors = torch.linalg.eigh(sym(matrix))
    return (vectors * values.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.transpose(-1, -2)


class _TraceSqrt(torch.autograd.Function):
    """First-order VJP of tr(sqrt(A)), without differentiating eigenvectors.

    Repeated eigenvalues are safe. The small numerical floor has zero derivative
    below the floor; callers add a covariance ridge before reaching this point.
    """
    @staticmethod
    def forward(ctx, matrix):
        values, vectors = torch.linalg.eigh(sym(matrix))
        floor = 1e-12
        roots = values.clamp_min(floor).sqrt()
        derivative = torch.where(values > floor, 0.5 / roots, 0.0)
        ctx.save_for_backward(vectors, derivative)
        return roots.sum(dim=-1)

    @staticmethod
    def backward(ctx, grad_output):
        vectors, derivative = ctx.saved_tensors
        grad = (vectors * derivative.unsqueeze(-2)) @ vectors.transpose(-1, -2)
        return grad_output[..., None, None] * sym(grad)


def frechet(mean: Tensor, cov: Tensor, target_mean: Tensor,
            target_cov: Tensor, eps: float = 1e-4,
            target_root: Tensor | None = None) -> Tensor:
    """FD with eps*I on BOTH covariances. Target statistics are fixed.

    Returns one value per leading index. Supports first-order training;
    higher-order differentiation of the custom VJP is not supported.
    """
    eye = torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
    a, b = sym(cov) + eps * eye, sym(target_cov) + eps * eye
    root = psd_sqrt(b) if target_root is None else target_root
    cross = _TraceSqrt.apply(sym(root @ a @ root))
    return ((mean - target_mean).square().sum(-1)
            + a.diagonal(dim1=-2, dim2=-1).sum(-1)
            + b.diagonal(dim1=-2, dim2=-1).sum(-1) - 2 * cross)
