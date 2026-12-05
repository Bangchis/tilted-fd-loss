"""One teacher cache for both E3 and E4; no PCA or clustering."""
import torch

from .tilted_stats import covariance, tilted_moments


def validate_features(features):
    if not features:
        raise ValueError("features must contain at least one encoder")
    n = len(next(iter(features.values())))
    for name, x in features.items():
        if x.ndim != 2 or len(x) != n or n < 2 or x.shape[1] < 1:
            raise ValueError(f"{name}: expected aligned [N>=2, D>=1] features")
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"{name}: features must be finite floating-point tensors")


@torch.no_grad()
def build_cache(features, n_random=8, strength=0.5, seed=0,
                scale_floor=1e-6, dtype=torch.float64):
    """Rows MUST refer to the same images in every encoder.

    Directions: zero, then n_random/2 random unit vectors and their negatives.
    Teacher and student use the SAME teacher-fitted coordinate standardization.
    """
    validate_features(features)
    if n_random < 0 or n_random % 2 or strength < 0 or scale_floor <= 0:
        raise ValueError("n_random must be even/nonnegative; strength>=0; scale_floor>0")
    if isinstance(dtype, str):
        dtype = {"float32": torch.float32, "float64": torch.float64}.get(dtype)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("statistics require float32 or float64")
    rng = torch.Generator().manual_seed(seed)
    cache = {"version": 2, "target_space": "raw", "seed": seed, "strength": strength,
             "n_random": n_random, "normalization": {}, "directions": {}, "targets": {}}
    normalized, raw = {}, {}
    for name in sorted(features):
        x = features[name].detach().to(device="cpu", dtype=dtype)
        raw[name] = x
        center, scale = x.mean(0), x.std(0, correction=0).clamp_min(scale_floor)
        cache["normalization"][name] = {"center": center, "scale": scale}
        normalized[name] = (x - center) / scale
        v = torch.randn(n_random // 2, x.shape[1], generator=rng, dtype=dtype)
        v = strength * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cache["directions"][name] = torch.cat([torch.zeros(1, x.shape[1], dtype=dtype), v, -v])
    for source, x in normalized.items():
        for target, y in raw.items():
            _, mean, second, ess = tilted_moments(x, y, cache["directions"][source])
            cache["targets"][f"{source}->{target}"] = {
                "mean": mean, "cov": covariance(mean, second), "ess": ess}
    return cache
