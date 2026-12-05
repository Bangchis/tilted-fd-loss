"""FLUX generator + official FD-Loss representation models and pooling."""
from pathlib import Path

import torch

from frechet_distance.repr_models import load_repr_model
from frechet_distance.judges import extract_judge_features


class FluxBackend:
    def __init__(self, config, device):
        from models.flux2_klein import Flux2KleinStudent
        self.device = torch.device(device)
        self.student = Flux2KleinStudent(config["model"], device)
        self.judges = {}
        for key, spec in config["encoders"].items():
            model, _, _, _ = load_repr_model(spec["name"], device=device, target_size=spec["target_size"])
            self.judges[key] = {"model": model.eval().requires_grad_(False), "pool_type": spec["pool_type"]}
        self.prompts = [s.strip() for s in Path(config["data"]["prompts"]).read_text(encoding="utf-8").splitlines() if s.strip()]
        if not self.prompts:
            raise ValueError("prompt file is empty")

    def set_training(self, training):
        self.student.train(training)
        for judge in self.judges.values():
            judge["model"].eval()

    def sample(self, n, rng, teacher=False):
        indices = torch.randint(len(self.prompts), (n,), generator=rng).tolist()
        prompts = [self.prompts[i] for i in indices]
        return self.student.teacher_sample(prompts, rng) if teacher else self.student(prompts, rng)

    def features(self, images):
        return {name: extract_judge_features(judge, images) for name, judge in self.judges.items()}


def build_backend(config, device):
    if config["backend"] != "flux2_klein":
        raise ValueError("backend must be flux2_klein")
    return FluxBackend(config, device)
