"""Aligned feature collection: every encoder sees the very same sample batch."""
import torch


@torch.no_grad()
def collect_features(backend, n, batch_size, rng, teacher=False):
    if n < 2 or batch_size < 1:
        raise ValueError("need n>=2 and batch_size>=1")
    batches, samples = {}, None
    for start in range(0, n, batch_size):
        x = backend.sample(min(batch_size, n - start), rng, teacher=teacher)
        if samples is None:
            samples = x[:16].detach().cpu()
        for name, features in backend.features(x).items():
            batches.setdefault(name, []).append(features.detach().float().cpu())
    return {name: torch.cat(xs) for name, xs in batches.items()}, samples
