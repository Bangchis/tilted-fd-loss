# Bàn giao E3/E4

Repo hiện dựa trực tiếp trên [FD-Loss chính thức](https://github.com/Jiawei-Yang/FD-Loss), commit `5c03b8112fec8b9432631e4ce053c0d918cc24bc`. Đọc [UPSTREAM](UPSTREAM.md) để biết file giữ nguyên/file sửa. Không còn phụ thuộc `Bangchis/dual-fd-loss`.

## Chạy trên máy đích

1. Cài PyTorch CUDA phù hợp và `pip install -e ".[flux,dev]"`; chạy pytest.
2. Chuẩn bị training prompts cùng E1. Đối chiếu encoder checkpoint, resolution, pooling, preprocessing, scheduler và seed với E1 thực tế.
3. Tạo lại teacher cache bằng `precache_tfd.py`. Cache v0.1 dùng feature space và Inception khác nên không được tái sử dụng.
4. Đo một vài steps với `main_tfd.py --steps 2 --out runs/smoke_e3`, kiểm tra gradients LoRA, ESS, finite loss và VRAM; chạy tương tự E4.
5. Chạy pilot từ run mới, với config E3/E4 cùng initialization/cache/budget. Không dùng checkpoint smoke như initialization riêng cho một experiment.

Config giữ LoRA 96/192, student 1 step, teacher 50 steps/CFG 4, batch 16, 512×512, 1.000 updates, model EMA 0.99; thêm 1.024 student warm-start samples và detached-FD normalization.

## Các điểm sửa chính

- Thuật toán: `frechet_distance/tilted.py`, `tilted_cache.py`, `queue.py`.
- FD solver: `frechet_distance/losses.py`, dùng chung upstream/TFD.
- Generator: `models/flux2_klein.py`.
- Encoder: `frechet_distance/repr_models.py` + `judges.py`, dùng nguyên helper upstream.
- Training: `utils/tfd_training.py`; entry point `main_tfd.py`.
- Hyperparameters: `configs/e3.yaml`, `configs/e4.yaml`.

Chỉ LoRA được optimize/EMA; VAE, text encoder và image encoders frozen/eval nhưng vẫn giữ input gradients. Student forward gọi transformer/VAE trực tiếp; inference pipeline chỉ dùng cho teacher với adapters disabled.

Full covariance và giữ graph qua generator/VAE/encoders có thể tốn VRAM. Nếu thêm staged backward, gộp feature của toàn batch trước loss, giữ sample alignment giữa encoder và chỉ cập nhật feature EMA một lần. TFD runner hiện không có DDP; upstream main_fd.py vẫn có đường distributed riêng.

Metric hiện có: raw held-out teacher FD từng encoder, ESS, effective rank, tensor ảnh EMA. Bổ sung CLIPScore, prompt×seed diversity, ảnh grid và GPU-hours theo protocol E1. So sánh nhiều seed trước khi kết luận hiệu quả.

Giới hạn: chưa xác minh pretrained FLUX trên GPU, BF16, VRAM batch 16 hoặc chất lượng ảnh. Kiểm tra tensor/unit tests không thay thế các bước đó.
