"""Generate teacher features once, reserve held-out samples, then cache E3/E4."""
import argparse
from pathlib import Path

import torch

from frechet_distance.tilted_cache import build_cache
from utils.tfd_config import load_config
from utils.tfd_data import collect_features
from utils.tfd_backend import build_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e3.yaml")
    parser.add_argument("--out", default="data/teacher.pt")
    parser.add_argument("--features", help="Optional aligned dict[name, Tensor[N,D]], bypass generation")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["train"].get("cpu_threads", 1))
    n, heldout = config["data"]["reference_samples"], config["data"]["heldout_samples"]
    if args.features:
        features = torch.load(args.features, map_location="cpu", weights_only=True)
        if any(len(x) != n + heldout for x in features.values()):
            raise ValueError("feature count must equal reference_samples + heldout_samples")
    else:
        backend = build_backend(config, config["train"]["device"])
        backend.set_training(False)
        with torch.autocast(device_type=torch.device(config["train"]["device"]).type,
                            dtype=torch.bfloat16, enabled=config["train"]["bf16"]):
            features, _ = collect_features(backend, n + heldout, config["data"]["batch_size"],
                                           torch.Generator().manual_seed(config["seed"] + 20000), teacher=True)
    cache = build_cache({k: x[:n] for k, x in features.items()}, **config["tilt"], seed=config["seed"])
    bundle = {"cache": cache, "heldout": {k: x[n:] for k, x in features.items()},
              "signature": {k: config.get(k) for k in ("backend", "model", "encoders", "data", "tilt")}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out)
    print(f"Saved {out}: {n} reference + {heldout} held-out samples; {len(cache['targets'])} encoder pairs")


if __name__ == "__main__":
    main()
