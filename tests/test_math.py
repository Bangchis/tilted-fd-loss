import math

import numpy as np
import pytest
import torch

from frechet_distance.tilted import TiltedFDLoss
from frechet_distance.tilted_cache import build_cache
from frechet_distance.queue import MomentEMA
from frechet_distance.losses import _TraceSqrt
from frechet_distance.tilted_stats import covariance, frechet, tilted_moments


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(12)
    torch.set_num_threads(1)


def features(n=32):
    x = torch.randn(n, 3, dtype=torch.float64)
    return {"a": x, "b": torch.cat([x.sin(), x[:, :1].square()], 1), "c": x[:, :2]}


def test_weighted_moments_match_independent_numpy():
    x, y, directions = torch.randn(23, 3).double(), torch.randn(23, 5).double(), torch.randn(9, 3).double()
    logz, mean, second, ess = tilted_moments(x, y, directions)
    for k, direction in enumerate(directions.numpy()):
        logits = x.numpy() @ direction
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        mu = np.average(y.numpy(), axis=0, weights=weights)
        centered = y.numpy() - mu
        cov = (centered.T * weights) @ centered
        np.testing.assert_allclose(mean[k].numpy(), mu, atol=1e-12)
        np.testing.assert_allclose(covariance(mean, second)[k].numpy(), cov, atol=1e-12)
        assert float(ess[k]) == pytest.approx(1 / np.sum(weights ** 2))
        assert float(logz[k]) == pytest.approx(np.log(np.exp(logits).mean()))


def test_partition_aware_ema_matches_pooled_exponential_weights():
    x = torch.randn(12, 3, dtype=torch.float64)
    x[6:] += 3  # deliberately very different partition functions
    directions = torch.randn(3, 3, dtype=torch.float64)
    lz, mean, second, _ = tilted_moments(x[:6], x[:6], directions)
    tracker = MomentEMA(mean, second, decay=0.8)
    tracker(lz, mean, second)
    lz, mean, second, _ = tilted_moments(x[6:], x[6:], directions)
    result_mean, result_second = tracker(lz, mean, second)
    mass = torch.tensor([0.8] * 6 + [0.2] * 6, dtype=x.dtype) / 6
    weights = ((directions @ x.T) + mass.log()).softmax(-1)
    torch.testing.assert_close(result_mean, weights @ x)
    torch.testing.assert_close(result_second, torch.einsum("kn,ni,nj->kij", weights, x, x))


def test_ema_covariance_keeps_between_batch_mean_variation():
    mean = torch.tensor([[0.]], dtype=torch.float64)
    tracker = MomentEMA(mean, mean[..., None], decay=0.5)
    tracker(torch.zeros(1), mean, mean[..., None])
    m, q = tracker(torch.zeros(1), mean + 2, mean[..., None] + 4)
    torch.testing.assert_close(covariance(m, q), torch.ones(1, 1, 1, dtype=torch.float64))


def test_frechet_known_diagonal_and_repeated_eigenvalues():
    mean = torch.tensor([1., 2.], dtype=torch.float64)
    cov = torch.diag(torch.tensor([4., 9.], dtype=torch.float64))
    eps = 1e-4
    expected = 5 + (math.sqrt(4 + eps) - math.sqrt(1 + eps)) ** 2 + (math.sqrt(9 + eps) - math.sqrt(1 + eps)) ** 2
    assert float(frechet(mean, cov, torch.zeros_like(mean), torch.eye(2).double(), eps)) == pytest.approx(expected)
    repeated = torch.eye(4, dtype=torch.float64, requires_grad=True)
    _TraceSqrt.apply(repeated).backward()
    torch.testing.assert_close(repeated.grad, torch.eye(4).double() * 0.5)


@pytest.mark.parametrize("mode", ["e3", "e4"])
def test_self_distance_and_gradcheck(mode):
    ref = features(16)
    cache = build_cache(ref, n_random=2)
    criterion = TiltedFDLoss(cache, mode, stats_decay=0, normalization="none")
    loss, _ = criterion(ref, update=False)
    assert abs(float(loss)) < 1e-9
    inputs = tuple((v[:5] + 0.1 * torch.randn_like(v[:5])).requires_grad_() for v in ref.values())
    def fn(*values):
        return criterion(dict(zip(ref, values)), update=False)[0]
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=2e-4, rtol=2e-3)


def test_zero_tilt_e3_and_e4_are_same_global_fd():
    ref, fake = features(), features(12)
    cache = build_cache(ref, n_random=0)
    e3 = TiltedFDLoss(cache, "e3", stats_decay=0)
    e4 = TiltedFDLoss(cache, "e4", stats_decay=0)
    assert len(e3.pairs) == 3 and len(e4.pairs) == 6
    torch.testing.assert_close(e3(fake)[0], e4(fake)[0])


def test_cross_encoder_source_receives_gradient_through_weights():
    source = torch.randn(9, 2, dtype=torch.float64, requires_grad=True)
    target = torch.randn(9, 4, dtype=torch.float64)
    directions = torch.randn(3, 2, dtype=torch.float64)
    _, mean, second, _ = tilted_moments(source, target, directions)
    (mean.square().sum() + covariance(mean, second).square().sum()).backward()
    assert torch.isfinite(source.grad).all() and source.grad.norm() > 0


@pytest.mark.parametrize("collapsed", [False, True])
def test_rank_deficient_small_batch_backward(collapsed):
    ref = {"a": torch.randn(40, 20, dtype=torch.float64), "b": torch.randn(40, 12, dtype=torch.float64)}
    criterion = TiltedFDLoss(build_cache(ref, n_random=2), "e4")
    fake = {k: (torch.zeros(3, v.shape[1], dtype=v.dtype) if collapsed else v[:3].clone()).requires_grad_()
            for k, v in ref.items()}
    loss, metrics = criterion(fake)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(x.grad).all() for x in fake.values())
    assert all(1 - 1e-8 <= float(v) <= 3 + 1e-8 for k, v in metrics.items() if k.startswith("ess"))


def test_history_detached_current_batch_differentiable():
    criterion = TiltedFDLoss(build_cache(features(), n_random=2), "e4")
    for _ in range(3):
        batch = {k: x.requires_grad_() for k, x in features(6).items()}
        loss, _ = criterion(batch)
        loss.backward()  # no retain_graph: previous step must not be retained
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in batch.values())
    before = {k: v.clone() for k, v in criterion.state_dict().items()}
    criterion(features(), update=False, use_ema=False)
    for k, v in criterion.state_dict().items():
        torch.testing.assert_close(v, before[k])


def test_invalid_alignment_and_single_encoder_e4():
    with pytest.raises(ValueError):
        build_cache({"a": torch.randn(3, 2), "b": torch.randn(4, 2)})
    with pytest.raises(ValueError):
        TiltedFDLoss(build_cache({"a": torch.randn(8, 2)}), "e4")


def test_e4_detects_changed_dependence_with_identical_marginals():
    x = torch.tensor([[-1.], [-1.], [1.], [1.]], dtype=torch.float64)
    teacher = {"a": x, "b": x.clone()}
    student = {"a": x.clone(), "b": -x}
    cache = build_cache(teacher, n_random=2)
    independent = TiltedFDLoss(cache, "e3", stats_decay=0)(student)[0]
    cross = TiltedFDLoss(cache, "e4", stats_decay=0)(student)[0]
    assert abs(float(independent)) < 1e-9  # every marginal distribution is identical
    assert float(cross) > 0.1  # alignment between the encoders has changed


def test_float32_cache_and_low_rank_gradient_are_finite():
    teacher = {"a": torch.randn(32, 16), "b": torch.randn(32, 8)}
    cache = build_cache(teacher, n_random=2, dtype="float32")
    criterion = TiltedFDLoss(cache, "e4")
    student = {k: v[:3].clone().requires_grad_() for k, v in teacher.items()}
    loss, _ = criterion(student)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v.grad).all() for v in student.values())
