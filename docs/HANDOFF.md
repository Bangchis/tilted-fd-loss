# Bàn giao tích hợp

Phạm vi đã chốt: E3/E4, DINOv2 + SigLIP + Inception, 8 hướng random ± và zero, không PCA/clustering; LoRA rank 96 / alpha 192, eval model EMA 0.99. Các thảo luận PCA/clustering trước đó trong chat đã được thay bằng quyết định này.

Core chỉ cần `dict[encoder_name, Tensor[N,D]]`; không phụ thuộc FLUX, timm, diffusion scheduler hay cấu trúc dataset. Backend có `student: nn.Module` và ba hàm `sample(n,rng,teacher=False)`, `features(samples)`, `set_training(bool)`. Sample RNG là CPU `torch.Generator` để dùng được với adapter noise hiện tại.

Điểm kết nối đã đọc ở repo nguồn:

- [Flux2KleinGenerator](https://github.com/Bangchis/dual-fd-loss/blob/main/dualfd/generators/flux2_klein.py): `sample_noise`, `encode_prompts`, `generate`, `decode`, `teacher_sample`.
- [TimmEncoder](https://github.com/Bangchis/dual-fd-loss/blob/main/dualfd/encoders.py): differentiable resize/normalize, pooled features.
- [Config](https://github.com/Bangchis/dual-fd-loss/blob/main/dualfd/config.py): `Flux2KleinConfig`.

File blob SHA đã đọc: generator `8b93745c8f652e66bf7f9f68b5f792cd038e5fe1`, encoder `3fa6f603403f6cf5461b1cd87e0ab1962a9c54c4`, config `c0781d80450aa205a6f1cb774bf2f617041056f0`. Đây là SHA của **file**, không phải commit để `git checkout`.

Trước thí nghiệm GPU, nối vào checkpoint E1 thực tế, kiểm tra trainable params chỉ là LoRA, và kiểm tra gradient từ loss qua encoder/VAE tới LoRA. VAE, text encoder và image encoders phải giữ eval mode. Public repo nguồn cũng ghi pretrained FLUX chưa được xác nhận bằng run thật.

Tập prompt, seed sinh ảnh, scheduler, teacher CFG/steps, encoder checkpoint/preprocessing, chuẩn hóa, learning rate và budget phải đối chiếu với E1. Các default DINO-L/14, SigLIP-B/16 và timm Inception trong template là lựa chọn cụ thể để chạy; không có bằng chứng chúng trùng cấu hình E1 của bạn.

Đo peak VRAM và thời gian một step trước pilot. Core dùng covariance full; nếu thêm chunk/staged backward thì phải tính loss trên feature batch gộp và cập nhật EMA một lần. Microbatch độc lập thay đổi objective. Không tự bật PCA hoặc giảm batch mà gọi đó là cùng thí nghiệm.

Eval hiện chỉ có normalized feature FD, effective rank và tensor samples EMA. Bên chạy thực nghiệm bổ sung metric chuẩn của E1, CLIPScore, fixed prompt × nhiều seeds, ảnh grid, wall time/GPU hours; báo mean/variance qua nhiều seed trước khi kết luận E4 tốt hơn E3. Chỉ số FD trong template không được gọi là benchmark FID.

Các phần chưa xác minh: pretrained weights, GPU BF16/VRAM, số liệu chất lượng ảnh, tốc độ hội tụ so với E1. Tách rõ chúng khỏi các test toán/CPU đã pass.
