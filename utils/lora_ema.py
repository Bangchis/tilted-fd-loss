from contextlib import contextmanager
import torch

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
