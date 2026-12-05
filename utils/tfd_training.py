"""One readable training loop, explicit checkpoint state, EMA evaluation."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
import numpy as np

from frechet_distance.metrics import compute_fid
from .tfd_data import collect_features
from .lora_ema import ModelEMA
from frechet_distance.tilted import TiltedFDLoss
from .tfd_backend import build_backend


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def _comparable(config):
    result = deepcopy(config)
    for key in ("steps", "out"):
        result["train"].pop(key, None)
    return result


@torch.no_grad()
def evaluate(backend, ema, evaluator, config, step, out):
    was_training = backend.student.training
    backend.set_training(False)
    try:
        with ema.apply(backend.student):
            with torch.autocast(device_type=backend.device.type, dtype=torch.bfloat16,
                                enabled=config["train"]["bf16"]):
                features, samples = collect_features(backend, config["eval"]["samples"],
                                                     config["eval"]["batch_size"],
                                                     torch.Generator().manual_seed(config["seed"] + 30000))
    finally:
        backend.set_training(was_training)
    result = {"step": step}
    for name, x in features.items():
        values = x.double().numpy()
        ref_mean, ref_cov = evaluator[name]
        result[f"fd_ema/{name}"] = compute_fid(values.mean(0), np.cov(values, rowvar=False), ref_mean, ref_cov)
        singular = torch.linalg.svdvals(x.double() - x.double().mean(0)).square()
        total = singular.sum()
        p = singular / total.clamp_min(1e-20)
        result[f"effective_rank/{name}"] = float((-(p * p.clamp_min(1e-20).log()).sum()).exp()) if total > 1e-20 else 0.
    torch.save(samples, out / "samples_ema.pt")
    with (out / "eval.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return result


def train(config, cache_path, resume=None):
    cfg = config["train"]
    device = torch.device(cfg["device"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(cfg.get("cpu_threads", 1))
    backend = build_backend(config, device)
    backend.set_training(True)
    bundle = torch.load(cache_path, map_location="cpu", weights_only=True)
    # Prevent stale targets after changes to encoder/model/data settings.
    signature = {k: config.get(k) for k in ("backend", "model", "encoders", "data", "tilt")}
    if bundle["signature"] != signature:
        raise ValueError("cache configuration differs; rebuild the teacher cache")
    criterion = TiltedFDLoss(bundle["cache"], **config["loss"]).to(device)
    evaluator = {name: (x.double().numpy().mean(0), np.cov(x.double().numpy(), rowvar=False))
                 for name, x in bundle["heldout"].items()}
    parameters = [p for p in backend.student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=0)
    ema = ModelEMA(backend.student, cfg["model_ema"])
    rng = torch.Generator().manual_seed(config["seed"] + 10000)
    # Hash without loading a potentially multi-GB cache into another bytes object.
    with Path(cache_path).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash(f)
    start = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("version") != 2:
            raise ValueError("v0.2 requires a fresh run; old checkpoints are incompatible")
        if state["cache_sha256"] != digest or _comparable(state["config"]) != _comparable(config):
            raise ValueError("resume requires the same cache and training config (except steps/out)")
        if state["student"].keys() != trainable_state(backend.student).keys():
            raise ValueError("trainable parameters differ from checkpoint")
        backend.student.load_state_dict(state["student"], strict=False)
        criterion.load_state_dict(state["criterion"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = state["step"]
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if start == 0:
        backend.set_training(False)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg["bf16"]):
            initial, _ = collect_features(backend, cfg["warm_start_samples"], cfg["warm_start_batch_size"],
                                          torch.Generator().manual_seed(config["seed"] + 40000))
        criterion.initialize(initial)
        backend.set_training(True)
        print(f"Initialized student statistics with {cfg['warm_start_samples']} samples", flush=True)
        evaluate(backend, ema, evaluator, config, 0, out)
    for step in range(start + 1, cfg["steps"] + 1):
        for group in optimizer.param_groups:
            group["lr"] = cfg["lr"] * min(1., step / max(1, cfg["warmup"]))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg["bf16"]):
            features = backend.features(backend.sample(cfg["batch_size"], rng))
        loss, metrics = criterion(features)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip"], error_if_nonfinite=True)
        optimizer.step()
        ema.update(backend.student)
        if step % cfg["log_every"] == 0 or step == 1:
            record = {"step": step, "loss": float(loss.detach()), "grad_norm": float(norm),
                      **{k: float(v) for k, v in metrics.items()}}
            with (out / "train.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"step={step} loss={record['loss']:.6f}", flush=True)
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            evaluate(backend, ema, evaluator, config, step, out)
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            state = {"version": 2, "step": step, "config": config, "cache_sha256": digest,
                     "student": trainable_state(backend.student), "criterion": criterion.state_dict(),
                     "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                     "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
            torch.save(state, out / "checkpoint.tmp")
            (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
    return out


def _hash(file):
    digest = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()
