def build_backend(config, device):
    if config["backend"] == "dualfd":
        from .dualfd import DualFDBackend
        return DualFDBackend(config, device)
    raise ValueError("backend must be dualfd")
