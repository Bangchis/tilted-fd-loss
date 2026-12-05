# Nguồn và phạm vi sửa đổi

Upstream: https://github.com/Jiawei-Yang/FD-Loss
Commit: `5c03b8112fec8b9432631e4ce053c0d918cc24bc`
License: MIT, giữ nguyên copyright FD-Loss Authors trong [LICENSE](../LICENSE).

Import đầy đủ 61 file của snapshot upstream. README gốc lưu tại [UPSTREAM_README](UPSTREAM_README.md); hướng dẫn canonical tại [repo gốc](https://github.com/Jiawei-Yang/FD-Loss). Original ImageNet entry points/models/scripts vẫn được giữ.

## File upstream có sửa

| File | Thay đổi |
|---|---|
| `frechet_distance/losses.py` | Thêm batch axes, optional ridge và stable trace-square-root VJP; giữ default API/upstream normalization conventions |
| `frechet_distance/queue.py` | Giữ FeatureQueue; thêm MomentEMA có partition mass cho TFD và population initialization |
| `frechet_distance/metrics.py` | Bỏ argument SciPy sqrtm `disp` đã bị loại khỏi SciPy mới |
| `models/__init__.py` | Lazy import các export gốc, để FLUX/core không kéo toàn bộ model dependencies |
| `.gitignore` | Thêm output/cache của TFD |
| `README.md` | Hướng dẫn E3/E4 và migration |

Các wrapper encoder, judge pooling, Inception implementation, upstream training loop và model implementations còn lại giữ nguyên snapshot. Không khẳng định đã tái lập tất cả experiments upstream.

## Phần bổ sung

`tilted.py`, `tilted_cache.py`, `tilted_stats.py`, `models/flux2_klein.py`, các helper `utils/tfd_*.py`/`lora_ema.py`, CLI E3/E4, config, test và tài liệu.

Adapter FLUX gọi API của [Diffusers Flux2KleinPipeline](https://huggingface.co/docs/diffusers/api/pipelines/flux2), tự viết đường forward có gradient cho student. Pipeline/helper implementation được dùng như dependency, không sao chép vào repo.

So với v0.1: chuyển toàn bộ extension khỏi `src/tfd`, bỏ dependency dual-fd-loss, FD trên raw features, detached loss normalization, official Inception/encoder wrappers, warm-start student statistics và raw official metrics. Cache/checkpoint schema nâng lên v2.
