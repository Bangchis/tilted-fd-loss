"""Upstream exports, loaded lazily so FLUX does not load unrelated generators."""
from importlib import import_module

_EXPORTS = {
    "JiTDenoiser_models": ".denoiser_jit", "DiffusersAutoencoderKL": ".autoencoder",
    "VAE_models": ".autoencoder", "iMFDenoiser_models": ".denoiser_imf",
    "pMFDenoiser_models": ".denoiser_pmf", "EMAModel": "utils.ema_util",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
