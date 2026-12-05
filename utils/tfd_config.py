from pathlib import Path

import yaml


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config["train"]["batch_size"] < 2 or config["train"]["steps"] < 1:
        raise ValueError("batch_size>=2 and steps>=1 required")
    if config["train"]["warm_start_samples"] < 2 or config["train"]["warm_start_batch_size"] < 1:
        raise ValueError("warm_start_samples>=2 and warm_start_batch_size>=1 required")
    return config
