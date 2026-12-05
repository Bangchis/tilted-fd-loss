"""The integration API: loss, metrics = criterion(features_by_encoder)."""
import torch
from torch import nn

from .tilted_cache import validate_features
from .queue import MomentEMA
from .tilted_stats import covariance, frechet, psd_sqrt, tilted_moments


class _EncoderSpace(nn.Module):
    def __init__(self, norm, directions):
        super().__init__()
        self.register_buffer("center", norm["center"].clone())
        self.register_buffer("scale", norm["scale"].clone())
        self.register_buffer("directions", directions.clone())

    def forward(self, x):
        if x.shape[1] != self.center.numel():
            raise ValueError("encoder feature dimension differs from teacher cache")
        return (x.to(self.center) - self.center) / self.scale


class _Pair(nn.Module):
    def __init__(self, target, decay, eps):
        super().__init__()
        mean, cov = target["mean"], target["cov"]
        self.register_buffer("target_mean", mean.clone())
        self.register_buffer("target_cov", cov.clone())
        self.register_buffer("target_root", psd_sqrt(cov + eps * torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)))
        self.ema = MomentEMA(mean, cov, decay)


class TiltedFDLoss(nn.Module):
    def __init__(self, cache, mode="e3", stats_decay=0.99, eps=1e-4,
                 normalization="fd", norm_eps=0.01):
        super().__init__()
        if cache.get("version") != 2 or mode not in ("e3", "e4") or eps <= 0:
            raise ValueError("expected cache v2, mode e3/e4, eps>0; rebuild v1 caches")
        if normalization not in ("fd", "none") or norm_eps <= 0:
            raise ValueError("normalization must be fd/none and norm_eps>0")
        self.normalization, self.norm_eps = normalization, norm_eps
        self.mode, self.eps = mode, eps
        self.names = sorted(cache["normalization"])
        # ModuleList keeps arbitrary encoder names out of state_dict path syntax.
        self.spaces = nn.ModuleList([_EncoderSpace(cache["normalization"][n], cache["directions"][n])
                                     for n in self.names])
        self.indices = [(i, j) for i in range(len(self.names)) for j in range(len(self.names))
                        if (i == j if mode == "e3" else i != j)]
        if not self.indices:
            raise ValueError("E4 requires at least two encoders")
        self.pairs = nn.ModuleList([_Pair(cache["targets"][f"{self.names[i]}->{self.names[j]}"],
                                         stats_decay, eps) for i, j in self.indices])

    @torch.no_grad()
    def initialize(self, features):
        """Initialize ALL tilt histories from the initial student population."""
        validate_features(features)
        if set(features) != set(self.names):
            raise ValueError("warm-start encoders do not match the teacher cache")
        raw = [features[n].to(space.center) for n, space in zip(self.names, self.spaces)]
        source = [space(x) for space, x in zip(self.spaces, raw)]
        for (i, j), pair in zip(self.indices, self.pairs):
            log_z, mean, second, _ = tilted_moments(source[i], raw[j], self.spaces[i].directions)
            pair.ema.initialize(log_z, mean, second)

    def forward(self, features, update=True, use_ema=True):
        """Call once per optimizer step. update=False leaves statistics unchanged.

        use_ema=False computes batch-only statistics for evaluation. Student
        weights are never detached; teacher buffers and previous EMA are fixed.
        Disable autocast for all statistics, even inside a mixed precision loop.
        """
        validate_features(features)
        if set(features) != set(self.names):
            raise ValueError(f"expected encoders {self.names}, got {sorted(features)}")
        device = self.spaces[0].center.device
        with torch.autocast(device_type=device.type, enabled=False):
            raw = [features[n].to(space.center) for n, space in zip(self.names, self.spaces)]
            x = [space(value) for space, value in zip(self.spaces, raw)]
            losses, metrics = [], {}
            for (i, j), pair in zip(self.indices, self.pairs):
                log_z, mean, second, ess = tilted_moments(x[i], raw[j], self.spaces[i].directions)
                if use_ema:
                    mean, second = pair.ema(log_z, mean, second, update)
                fd = frechet(mean, covariance(mean, second), pair.target_mean,
                             pair.target_cov, self.eps, pair.target_root)
                # Same detached-FD normalization as upstream main_fd.py.
                value = (fd / (fd.detach() + self.norm_eps)).mean() if self.normalization == "fd" else fd.mean()
                key = f"{self.names[i]}->{self.names[j]}"
                losses.append(value)
                metrics[f"fd/{key}"] = fd.mean().detach()
                metrics[f"ess_min/{key}"] = ess.min().detach()
            # Sum over target encoders, average over incoming sources and tilts.
            incoming = 1 if self.mode == "e3" else len(self.names) - 1
            return torch.stack(losses).sum() / incoming, metrics
