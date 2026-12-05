"""Tiny injected components test graph/mode/adapter lifecycle; no pretrained claim."""
import sys
from types import SimpleNamespace

import pytest
import torch

from models.flux2_klein import Flux2KleinStudent
from utils.tfd_config import load_config


class _Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor(.1))
        self.config = SimpleNamespace(in_channels=4)
        self.adapters_enabled = True

    @property
    def dtype(self):
        return self.base.dtype

    def add_adapter(self, config):
        self.adapter_config = config
        self.lora = torch.nn.Parameter(torch.tensor(.05))

    def enable_gradient_checkpointing(self):
        self.checkpointing = True

    def disable_adapters(self):
        self.adapters_enabled = False

    def enable_adapters(self):
        self.adapters_enabled = True

    def forward(self, hidden_states, **kwargs):
        return (hidden_states * (self.base + self.lora),)


class _VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Conv2d(1, 3, 1)
        self.bn = torch.nn.BatchNorm2d(4)
        self.config = SimpleNamespace(batch_norm_eps=1e-5)

    @property
    def dtype(self):
        return self.decoder.weight.dtype

    def decode(self, x, **kwargs):
        return (self.decoder(x),)


class _Pipe:
    def __init__(self):
        self.transformer, self.vae = _Transformer(), _VAE()
        self.text_encoder = torch.nn.Linear(1, 1)
        self.vae_scale_factor = 1
        self.fail = False

    def to(self, device):
        return self

    def set_progress_bar_config(self, **kwargs):
        return None

    def encode_prompt(self, prompt, **kwargs):
        return torch.zeros(len(prompt), 1, 4), torch.zeros(len(prompt), 1, 4)

    def prepare_latents(self, batch_size, generator, **kwargs):
        return torch.randn(batch_size, 4, 4, generator=generator), torch.zeros(batch_size, 4, 4)

    def _unpatchify_latents(self, grid):
        return torch.nn.functional.pixel_shuffle(grid, 2)

    def __call__(self, **kwargs):
        assert not self.transformer.adapters_enabled
        assert not self.transformer.training
        if self.fail:
            raise RuntimeError("teacher interrupted")
        return SimpleNamespace(images=torch.zeros(len(kwargs["prompt"]), 3, 4, 4))


def student(monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=lambda **kw: SimpleNamespace(**kw)))
    cfg = load_config("configs/e3.yaml")["model"]
    cfg.update(height=4, width=4, weights_dtype="fp32")
    model = Flux2KleinStudent(cfg, "cpu", pipe=_Pipe())
    model._sigmas = torch.tensor([1., 0.])
    return model


def test_student_gradient_reaches_only_lora_through_frozen_vae(monkeypatch):
    model = student(monkeypatch).train()
    images = model(["a", "b"], torch.Generator().manual_seed(3))
    images.square().mean().backward()
    assert images.shape == (2, 3, 4, 4)
    assert model.transformer.lora.grad is not None
    assert model.transformer.lora.grad.abs() > 0
    assert model.transformer.base.grad is None
    assert all(p.grad is None for p in model.vae.parameters())
    assert not model.vae.training and not model.pipe.text_encoder.training
    assert model.transformer.adapter_config.r == 96
    assert model.transformer.adapter_config.lora_alpha == 192


@pytest.mark.parametrize("fail", [False, True])
def test_teacher_restores_adapters_and_clears_student_schedule(monkeypatch, fail):
    model = student(monkeypatch).train()
    model.pipe.fail = fail
    if fail:
        with pytest.raises(RuntimeError, match="teacher interrupted"):
            model.teacher_sample(["a"], torch.Generator())
    else:
        assert not model.teacher_sample(["a"], torch.Generator()).requires_grad
    assert model.transformer.adapters_enabled and model.transformer.training
    assert model._sigmas is None
