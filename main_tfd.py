import argparse

from utils.tfd_config import load_config
from utils.tfd_training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/e3.yaml")
    parser.add_argument("--cache", default="data/teacher.pt")
    parser.add_argument("--mode", choices=["e3", "e4"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out")
    parser.add_argument("--resume")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.mode:
        config["loss"]["mode"] = args.mode
    if args.steps is not None:
        if args.steps < 1:
            parser.error("--steps must be positive")
        config["train"]["steps"] = args.steps
    if args.out:
        config["train"]["out"] = args.out
    train(config, args.cache, args.resume)


if __name__ == "__main__":
    main()
