from copy import deepcopy

import pytest
import torch

from utils.lora_ema import ModelEMA
from frechet_distance.tilted_cache import build_cache
from utils.tfd_config import load_config
from utils.tfd_data import collect_features
from utils import tfd_training as trainer
from utils.tfd_training import train


def test_model_ema_only_trainable_and_restores_after_error():
    model = torch.nn.Linear(2, 2)
    model.bias.requires_grad_(False)
    original = model.weight.detach().clone()
    ema = ModelEMA(model, decay=0.5)
    assert list(ema.shadow) == ["weight"]
    with torch.no_grad():
        model.weight.add_(2)
    ema.update(model)
    with pytest.raises(RuntimeError):
        with ema.apply(model):
            torch.testing.assert_close(model.weight, original + 1)
            raise RuntimeError("evaluation failed")
    torch.testing.assert_close(model.weight, original + 2)


class _TestBackend:
    """Small test fixture for checkpoint logic; never exposed by the runner."""
    def __init__(self, device):
        self.device = torch.device(device)
        self.student = torch.nn.Linear(3, 3).to(device)

    def set_training(self, training):
        self.student.train(training)

    def sample(self, n, rng, teacher=False):
        noise = torch.randn(n, 3, generator=rng).to(self.device)
        return noise + 1 if teacher else self.student(noise)

    def features(self, samples):
        return {"a": samples, "b": samples.square()}


def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "build_backend", lambda config, device: _TestBackend(device))
    cfg = load_config("configs/e3.yaml")
    cfg["train"].update(steps=8, eval_every=4, save_every=4, out=str(tmp_path / "full"),
                        device="cpu", bf16=False, cpu_threads=1,
                        warm_start_samples=32, warm_start_batch_size=8)
    cfg["data"].update(reference_samples=128, heldout_samples=64)
    cfg["eval"].update(samples=64, batch_size=32)
    cfg["tilt"]["n_random"] = 2
    torch.manual_seed(cfg["seed"])
    backend = _TestBackend("cpu")
    features, _ = collect_features(backend, 192, 64, torch.Generator().manual_seed(5), teacher=True)
    bundle = {"cache": build_cache({k: x[:128] for k, x in features.items()}, **cfg["tilt"], seed=cfg["seed"]),
              "heldout": {k: x[128:] for k, x in features.items()},
              "signature": {k: cfg.get(k) for k in ("backend", "model", "encoders", "data", "tilt")}}
    cache = tmp_path / "cache.pt"
    torch.save(bundle, cache)
    train(cfg, cache)
    split = deepcopy(cfg)
    split["train"].update(steps=4, out=str(tmp_path / "split"))
    train(split, cache)
    split["train"]["steps"] = 8
    train(split, cache, tmp_path / "split" / "checkpoint.pt")
    full = torch.load(tmp_path / "full" / "checkpoint.pt", weights_only=True)
    resumed = torch.load(tmp_path / "split" / "checkpoint.pt", weights_only=True)
    for section in ("student", "criterion"):
        for key in full[section]:
            torch.testing.assert_close(full[section][key], resumed[section][key], atol=0, rtol=0)
    for key in full["ema"]["shadow"]:
        torch.testing.assert_close(full["ema"]["shadow"][key], resumed["ema"]["shadow"][key], atol=0, rtol=0)
    torch.testing.assert_close(full["rng"], resumed["rng"])
    # Changing the loss mode cannot silently reuse the old EMA/checkpoint.
    split["loss"]["mode"] = "e4"
    with pytest.raises(ValueError, match="resume requires"):
        train(split, cache, tmp_path / "split" / "checkpoint.pt")
