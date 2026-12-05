"""Thin integration with Bangchis/dual-fd-loss; no copied FLUX implementation.

Install that repository's [flux] extra first. Its pretrained FLUX path, and this
integration, still require validation on the actual GPU environment.
"""
from pathlib import Path

import torch
from torch import nn


class DualFDBackend:
    def __init__(self, config, device):
        from dualfd.config import Flux2KleinConfig
        from dualfd.encoders import TimmEncoder
        from dualfd.generators.flux2_klein import Flux2KleinGenerator

        self.device = torch.device(device)
        self.student = Flux2KleinGenerator(Flux2KleinConfig(**config["model"]), device)
        self.encoders = nn.ModuleDict({name: TimmEncoder(**spec)
                                      for name, spec in config["encoders"].items()})
        self.encoders.requires_grad_(False).eval().to(device)
        self.prompts = [s.strip() for s in Path(config["data"]["prompts"]).read_text(encoding="utf-8").splitlines()
                        if s.strip()]
        if not self.prompts:
            raise ValueError("prompt file is empty")

    def set_training(self, training):
        self.student.train(training)
        self.student.vae.eval()
        if self.student.pipe.text_encoder is not None:
            self.student.pipe.text_encoder.eval()
        self.encoders.eval()

    def sample(self, n, rng, teacher=False):
        indices = torch.randint(len(self.prompts), (n,), generator=rng).tolist()
        prompts = [self.prompts[i] for i in indices]
        if teacher:
            return self.student.teacher_sample(generator=rng, prompt=prompts)
        cond = self.student.encode_prompts(prompts)
        noise = self.student.sample_noise(n, self.device, generator=rng)
        # No no_grad/inference pipeline here: VAE and frozen encoders retain
        # their input gradients, all the way back to trainable LoRA parameters.
        return self.student.decode(self.student.generate(noise, cond))

    def features(self, images):
        return {name: encoder(images) for name, encoder in self.encoders.items()}
