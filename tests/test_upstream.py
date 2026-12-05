"""Regression checks against the upstream FD and population-moment formulas."""
import numpy as np
import pytest
import torch

from frechet_distance.losses import compute_frechet_distance_loss
from frechet_distance.metrics import compute_fid
from frechet_distance.queue import FeatureQueue
from frechet_distance.tilted import TiltedFDLoss
from frechet_distance.tilted_cache import build_cache
from frechet_distance.tilted_stats import covariance, tilted_moments


def test_upstream_loss_default_matches_numpy_sample_covariance():
    torch.manual_seed(5)
    reference = torch.randn(40, 4, dtype=torch.float64)
    sample = torch.randn(32, 4, dtype=torch.float64, requires_grad=True)
    mu, cov = reference.mean(0), torch.cov(reference.T)
    actual = compute_frechet_distance_loss(mu, cov, all_feats=sample)
    expected = compute_fid(mu.numpy(), cov.numpy(), sample.detach().numpy().mean(0),
                           np.cov(sample.detach().numpy(), rowvar=False))
    assert float(actual.detach()) == pytest.approx(expected, rel=1e-6)
    actual.backward()
    assert torch.isfinite(sample.grad).all()


def test_zero_tilt_warm_start_equals_upstream_ema():
    torch.manual_seed(8)
    reference = {"a": torch.randn(32, 4, dtype=torch.float64) * 5 + 7}
    initial = torch.randn(24, 4, dtype=torch.float64)
    current = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
    cache = build_cache(reference, n_random=0)
    criterion = TiltedFDLoss(cache, stats_decay=0.9, normalization="none")
    criterion.initialize({"a": initial})
    pair = criterion.pairs[0]
    upstream = FeatureQueue(size=24, feat_dim=4, ema_beta=0.9)
    upstream.accumulate_batch(initial[:10])
    upstream.accumulate_batch(initial[10:])
    upstream._finalize_streaming_init()
    mean, cov = upstream.build_feats_stats(current)
    # Warm-start precision: use the same float32->float64 population as upstream.
    criterion.initialize({"a": initial.float().double()})
    logz, m, q, _ = tilted_moments(current, current, torch.zeros(1, 4, dtype=current.dtype))
    our_m, our_q = pair.ema(logz, m, q, update=False)
    torch.testing.assert_close(our_m[0], mean)
    torch.testing.assert_close(covariance(our_m, our_q)[0], cov)
    # FD targets stay in raw representation coordinates, not standardized ones.
    torch.testing.assert_close(pair.target_mean[0], reference["a"].mean(0))
    raw_fd = compute_frechet_distance_loss(pair.target_mean[0], pair.target_cov[0],
                                          mu=mean, sigma=cov, eps=1e-4, stable=True, preserve_dtype=True)
    actual, _ = criterion({"a": current}, update=False)
    torch.testing.assert_close(actual, raw_fd)


def test_fd_normalization_gradient_matches_upstream_detached_scaling():
    torch.manual_seed(1)
    cache = build_cache({"a": torch.randn(32, 3, dtype=torch.float64)}, n_random=0)
    x = torch.randn(10, 3, dtype=torch.float64, requires_grad=True)
    raw = TiltedFDLoss(cache, stats_decay=0, normalization="none")
    normalized = TiltedFDLoss(cache, stats_decay=0, normalization="fd", norm_eps=.01)
    fd, _ = raw({"a": x}, update=False)
    raw_gradient = torch.autograd.grad(fd, x)[0]
    value, metrics = normalized({"a": x}, update=False)
    scaled_gradient = torch.autograd.grad(value, x)[0]
    torch.testing.assert_close(scaled_gradient, raw_gradient / (fd.detach() + .01))
    torch.testing.assert_close(metrics["fd/a->a"], fd.detach())


def test_weighted_warm_start_initializes_every_cross_pair():
    torch.manual_seed(10)
    features = {"a": torch.randn(24, 3, dtype=torch.float64), "b": torch.randn(24, 5, dtype=torch.float64)}
    cache = build_cache(features, n_random=2)
    criterion = TiltedFDLoss(cache, "e4")
    criterion.initialize(features)
    for pair in criterion.pairs:
        assert pair.ema.initialized
        torch.testing.assert_close(pair.ema.mean, pair.target_mean)
        torch.testing.assert_close(covariance(pair.ema.mean, pair.ema.second), pair.target_cov)


def test_old_teacher_cache_is_rejected():
    cache = build_cache({"a": torch.randn(8, 3)}, n_random=0)
    cache["version"] = 1
    with pytest.raises(ValueError, match="rebuild v1"):
        TiltedFDLoss(cache)
