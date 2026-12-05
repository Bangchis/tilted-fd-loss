# Tilted FD Loss — E3 / E4

Template PyTorch gọn cho **hai thí nghiệm đã chốt trong chat “Giải thích Posterior Distillation”**:

- **E3 — Independent TFD:** encoder A tính trọng số tilt và đo FD trên chính A.
- **E4 — Cross-encoder TFD:** encoder A tính trọng số, đo FD trên encoder B, với A ≠ B.

Lấy feature teacher thật để precache mean/covariance có trọng số; student học khớp các thống kê đó. Cả tilt và FD đều ở **feature space**. Đây là triển khai ý tưởng TFD cuối chat, không phải bản tái lập thuật toán Posterior Mean Distillation trong paper.

**Trạng thái:** đã kiểm tra toán/gradient/resume bằng unit tests trên CPU. Adapter FLUX dùng API của `Bangchis/dual-fd-loss`; chưa chạy pretrained FLUX hoặc ba pretrained encoder trên GPU.

## Cấu trúc

```text
configs/                 e3.yaml, e4.yaml
data/                    prompt mẫu; teacher cache do bạn tạo
src/tfd/
  stats.py               weighted moments, covariance, Fréchet distance
  cache.py               chuẩn hóa teacher, random ± tilt, precache mọi cặp
  losses.py              API TiltedFDLoss: E3 hoặc E4
  ema.py                 EMA thống kê + EMA trọng số model
  models/dualfd.py       adapter FLUX/encoder vào repo hiện có
  data.py                trích feature đồng bộ giữa các encoder
  config.py              đọc YAML
  trainer.py             training, eval EMA, checkpoint/resume, JSONL
scripts/                 precache.py, train.py
tests/                   kiểm tra toán, gradient, trạng thái training
docs/                    METHOD.md, HANDOFF.md, VALIDATION.md
```

## Cài đặt và kiểm tra

Từ thư mục dự án, với môi trường Python đã kích hoạt:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Unit tests dùng tensor và model nhỏ nội bộ trong `tests/`, không tải pretrained weights. Hai entry point mặc định dùng `configs/e3.yaml`.

## Ghép loss vào training loop đang có

```python
import torch
from tfd import build_cache, TiltedFDLoss

# dict[str, Tensor[N, D_encoder]], cùng ảnh/cùng thứ tự hàng ở mọi encoder.
cache = build_cache(teacher_features, n_random=8, strength=0.5, seed=42)
criterion = TiltedFDLoss(cache, mode="e4", stats_decay=0.99).to(device)

# Trong mỗi optimizer step:
optimizer.zero_grad(set_to_none=True)
images = student(noise, prompts)
features = {name: encoder(images) for name, encoder in encoders.items()}
loss, metrics = criterion(features)
loss.backward()
optimizer.step()
```

Freeze tham số encoder và gọi `encoder.eval()`, nhưng **không bọc student → VAE → encoder bằng `no_grad()`**. Gradient đi qua cả trọng số softmax tilt. Gọi loss **một lần trên toàn batch**, vì mỗi lần gọi mặc định cập nhật moment EMA. Microbatch accumulation thông thường không tương đương TFD của batch gộp.

`criterion(..., update=False, use_ema=False)` tính trên batch hiện tại và không sửa lịch sử. `ModelEMA` trong trainer chỉ theo dõi tham số trainable; eval tạm dùng EMA rồi khôi phục online weights.

## Chạy với FLUX hiện có

Cài [dual-fd-loss](https://github.com/Bangchis/dual-fd-loss) với extra `flux` trong cùng môi trường (`pip install -e "/path/to/dual-fd-loss[flux]"`), sau đó cài template này. Dùng checkout E1 thực tế của bạn nếu API tương thích; sửa riêng `models/dualfd.py` nếu API đã thay đổi.

Chuẩn bị `data/prompts.txt` theo `data/prompts.example.txt`, thay bằng tập prompt của E1. Đối chiếu encoder checkpoint, preprocessing và sampling với E1 trước khi so sánh.

```bash
python scripts/precache.py --config configs/e3.yaml --out data/flux_teacher.pt
python scripts/train.py --config configs/e3.yaml --cache data/flux_teacher.pt
python scripts/train.py --config configs/e4.yaml --cache data/flux_teacher.pt
```

Một cache dùng chung cho E3/E4. `runs/...` chứa `config.json`, `train.jsonl`, `eval.jsonl`, `checkpoint.pt` và `samples_ema.pt`.

```bash
python scripts/train.py --config configs/e3.yaml --cache data/flux_teacher.pt --steps 2000 --resume runs/e3/checkpoint.pt
```

Resume giữ model online, model EMA, moment EMA, optimizer và RNG. Chỉ được đổi `steps`/`out`; đổi thuật toán hoặc cache thì tạo run mới. CPU resume đã được kiểm tra khớp từng tensor; GPU có thể không tái lập từng bit.

Nếu đã có feature teacher đồng bộ, lưu `torch.save({"dino": ..., "siglip": ..., "inception": ...}, path)` rồi dùng `precache.py --features path`. Số hàng bằng `reference_samples + heldout_samples`; phần cuối dùng để eval, không đi vào training target. Phải bảo đảm sample ID/thứ tự hàng giữa các encoder trùng nhau: shape check không thể phát hiện tráo ảnh.

Config pilot: Base 4B → student 1 step; LoRA 96/192; teacher 50 steps, CFG 4; 512×512; batch 16; LR 1e-5; 1.000 steps; model EMA 0.99; eval mỗi 100 steps. Không PCA/clustering. Teacher cache có 10.000 ảnh train + 1.000 ảnh độc lập để eval.

**Giới hạn triển khai:** runner đơn GPU và backward trực tiếp, chưa có DDP/staged backward. Full covariance và căn ma trận có chi phí O(D²) bộ nhớ/O(D³) tính toán mỗi cặp/hướng; E3 có 27 FD, E4 có 54 FD mỗi step. Cần đo VRAM/thời gian trên máy đích; batch 16 không phải cam kết vừa VRAM. Core mặc định dùng float64, đổi `tilt.dtype` sang `float32` khi cần, tạo lại cache và kiểm tra sai số.

Eval hiện là FD toàn cục trên feature chuẩn hóa, đối chiếu ảnh teacher giữ riêng, cộng effective rank và mẫu EMA; không phải benchmark FID chuẩn, chưa có CLIPScore hoặc diversity theo từng prompt. Inception mặc định là timm ImageNet, không phải Inception weights riêng của bộ đo FID.

## Thay đổi ở đâu?

| Muốn đổi | Chỗ sửa |
|---|---|
| E3 ↔ E4, τ, số hướng, LR, EMA | YAML hoặc `--mode` |
| Backbone / cách sinh ảnh / encoder | `models/dualfd.py` hoặc backend mới cùng 4 hàm: `sample`, `features`, `set_training`, thuộc tính `student` |
| Công thức loss hoặc cách ghép cặp | `losses.py`, `stats.py` |
| Nguồn feature teacher | `precache.py --features` |
| Logging / metric riêng | `trainer.py` |

Chi tiết công thức: [METHOD](docs/METHOD.md). Kết quả kiểm tra: [VALIDATION](docs/VALIDATION.md). Bàn giao cho bên tích hợp: [HANDOFF](docs/HANDOFF.md).
