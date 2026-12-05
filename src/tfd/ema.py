"""Two independent EMAs: tilted sufficient statistics and trainable weights."""
import math
from contextlib import contextmanager

import torch
from torch import nn


class MomentEMA(nn.Module):
    def __init__(self, mean, second, decay):
        super().__init__()
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("log_z", torch.zeros_like(mean[..., 0]))
        self.register_buffer("mean", torch.zeros_like(mean))
        self.register_buffer("second", torch.zeros_like(second))

    def forward(self, log_z, mean, second, update=True):
        if self.initialized and self.decay > 0:
            # EMA of UNNORMALIZED Z, Z*mu, Z*M2, evaluated in log space.
            # A plain EMA of softmax-normalized batches loses partition masses.
            old = self.log_z.detach().clone() + math.log(self.decay)
            new = log_z + math.log1p(-self.decay)
            log_z = torch.logaddexp(old, new)
            a, b = (old - log_z).exp(), (new - log_z).exp()
            mean = a[:, None] * self.mean.detach().clone() + b[:, None] * mean
            second = (a[:, None, None] * self.second.detach().clone()
                      + b[:, None, None] * second)
        if update:
            with torch.no_grad():
                self.log_z.copy_(log_z)
                self.mean.copy_(mean)
                self.second.copy_(second)
                self.initialized.fill_(True)
        return mean, second


class ModelEMA:
    """Stores only trainable parameters (LoRA for FLUX), never the frozen base."""
    def __init__(self, model, decay=0.99):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(p.detach(), 1 - self.decay)

    @contextmanager
    def apply(self, model):
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.shadow}
        try:
            with torch.no_grad():
                for name, value in self.shadow.items():
                    params[name].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for name, value in backup.items():
                    params[name].copy_(value)

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state):
        if state["shadow"].keys() != self.shadow.keys():
            raise ValueError("EMA parameter names do not match")
        self.decay = state["decay"]
        for name, value in state["shadow"].items():
            self.shadow[name].copy_(value)
