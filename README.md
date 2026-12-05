# Tilted FD-Loss — E3 / E4

Bản mở rộng **trực tiếp từ codebase [Jiawei-Yang/FD-Loss](https://github.com/Jiawei-Yang/FD-Loss)** tại commit `5c03b8112fec8b9432631e4ce053c0d918cc24bc`. Giữ mã nguồn và MIT license upstream; thêm random exponential tilting cho FLUX.2 klein Base 4B.

- **E3:** tilt và đo FD trong cùng encoder.
- **E4:** tilt ở encoder A, đo FD ở encoder B, A ≠ B.
- DINOv2 + SigLIP + Inception; 4 hướng random và 4 hướng đối dấu + zero.
- LoRA 96/192, student 1 step, model EMA 0.99 để eval.
- Không PCA/clustering; không có cấu hình thí nghiệm toy.

## Cấu trúc

```text
frechet_distance/
  losses.py          FD upstream, mở rộng batched statistics và gradient ổn định
  queue.py           FeatureQueue upstream + weighted MomentEMA cho TFD
  repr_models.py     Encoder/preprocessing gốc
  judges.py          Pooling và helper gốc
  metrics.py         Metric gốc (tương thích SciPy mới)
  tilted.py          E3/E4, warm-start và detached-FD normalization
  tilted_cache.py    Teacher cache dùng chung E3/E4
  tilted_stats.py    Weighted moments; gọi FD solver ở losses.py
models/
  flux2_klein.py     Adapter Diffusers + LoRA mới, có gradient qua VAE
  ...                Các model ImageNet upstream
utils/tfd_*.py       Config, feature collection, backend và training TFD
main_tfd.py          Entry point E3/E4
precache_tfd.py      Teacher generation / nhập feature cache
main_fd.py           Entry point FD-Loss upstream, giữ để đối chiếu
configs/            e3.yaml, e4.yaml
tests/              Toán, upstream parity, resume, adapter mechanics
docs/               METHOD, HANDOFF, UPSTREAM, VALIDATION
```

## Cài đặt

Cài PyTorch phù hợp CUDA của máy, rồi từ thư mục repo:

```bash
python -m pip install -e ".[flux,dev]"
python -m pytest -q
```

Core/test toán chỉ cần `pip install -e ".[dev]"`. Test dùng tensor/model nhỏ nội bộ, không tải pretrained weights. Extra `flux` dùng cho FLUX và pretrained encoders. Các thí nghiệm ImageNet gốc dùng `requirements.txt` và hướng dẫn [upstream](https://github.com/Jiawei-Yang/FD-Loss).

Không cần cài repo `dual-fd-loss`.

## Chạy E3 / E4

Chuẩn bị `data/prompts.txt`, một prompt mỗi dòng, cùng dataset E1. Ví dụ định dạng ở `data/prompts.example.txt`.

```bash
python precache_tfd.py --config configs/e3.yaml --out data/teacher.pt
python main_tfd.py --config configs/e3.yaml --cache data/teacher.pt
python main_tfd.py --config configs/e4.yaml --cache data/teacher.pt
```

Hai experiment dùng cùng teacher cache. Config pilot: teacher 50 steps/CFG 4, ảnh 512×512, 10.000 reference + 1.000 held-out; student 1 step, batch 16, LR 1e-5, 1.000 updates, eval mỗi 100 steps.

Trước optimizer step đầu tiên, sinh **1.024 mẫu student** không gradient để khởi tạo statistics cho mọi cặp/hướng. Đây là `train.warm_start_samples`, khác `train.warmup` của learning rate. Khi resume, khôi phục statistics đã lưu và bỏ qua warm-start.

```bash
python main_tfd.py --config configs/e3.yaml --cache data/teacher.pt --steps 2000 --resume runs/e3/checkpoint.pt
```

Output gồm config, train/eval JSONL, checkpoint (LoRA online, EMA, statistics, optimizer, RNG), và `samples_ema.pt`. Resume chỉ cho đổi `steps/out`.

## Tích hợp loss

```python
from frechet_distance.tilted_cache import build_cache
from frechet_distance.tilted import TiltedFDLoss

cache = build_cache(teacher_features, n_random=8, strength=0.5, seed=42)
criterion = TiltedFDLoss(cache, mode="e4", normalization="fd").to(device)
criterion.initialize(initial_student_features)

optimizer.zero_grad(set_to_none=True)
images = student(noise, prompts)
features = {name: encoder(images) for name, encoder in encoders.items()}
loss, metrics = criterion(features)
loss.backward()
optimizer.step()
```

Các feature dict phải có cùng tên encoder và cùng thứ tự ảnh. Freeze encoder/VAE parameters nhưng giữ gradient đối với input. Gọi criterion một lần trên batch feature gộp; từng microbatch riêng không tương đương objective của batch lớn.

Đã có feature teacher: `precache_tfd.py --features path.pt` nhận dict các tensor `[N,D]` cùng thứ tự hàng; N bằng tổng reference + held-out. Dùng đúng encoder weights và preprocessing mới.

## Thay đổi so với v0.1

Loss dùng **FD trên feature gốc**; chuẩn hóa theo teacher chỉ dùng để chọn trọng số tilt. Mỗi FD được chia cho `FD.detach() + 0.01` như upstream; trung bình theo hướng/source rồi cộng các target encoder. Inception chuyển sang implementation/weights của FD-Loss gốc. Eval dùng raw FD từ metric upstream trên held-out teacher, với covariance N−1.

**Phải tạo lại teacher cache và bắt đầu run mới.** Cache/checkpoint v0.1 không tương thích. Loss log sau normalization không dùng để kết luận hội tụ; theo dõi raw `fd/...` và `fd_ema/...`.

Đây vẫn là pilot đơn GPU, backward trực tiếp, full covariance O(D²)/matrix solve O(D³). E4 cần 54 phép FD mỗi step; cần đo VRAM và thời gian trên máy đích. Chưa xác nhận pretrained FLUX, BF16 CUDA hoặc chất lượng ảnh thật. Các metric teacher-reference không phải kết quả ImageNet FID của paper.

[Bàn giao](docs/HANDOFF.md) · [Công thức](docs/METHOD.md) · [Nguồn và thay đổi upstream](docs/UPSTREAM.md) · [Kiểm chứng](docs/VALIDATION.md)
