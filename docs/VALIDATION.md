# Kiểm chứng cục bộ — 2026-12-05

Môi trường: Windows, Python 3.12.2, PyTorch 2.15.0+cpu, SciPy 1.18.1, Diffusers 0.43.0, PEFT 0.22.0, Transformers 5.26.0. Không GPU, không pretrained model. Cài đặt editable với extra flux/dev đã thành công.

## Toán và gradient

Suite hiện gồm **26 tests** khi có extra flux. Nếu chỉ cài core, module kiểm tra Diffusers thật được skip. Nội dung kiểm tra:

- Weighted mean/covariance và ESS đối chiếu NumPy độc lập.
- EMA của tilted sufficient statistics khớp phép gộp mẫu có trọng số, kể cả khi partition function khác lớn giữa hai batch.
- Covariance EMA giữ phần thay đổi mean giữa các batch.
- FD diagonal khớp công thức giải tích; repeated eigenvalues có gradient hữu hạn.
- `gradcheck` sai phân hữu hạn cho cả E3/E4, qua cả source và target features.
- Self-distance gần zero; zero tilt quy về cùng global FD ở E3/E4.
- Gradient hữu hạn với N<D và cả batch collapse hoàn toàn.
- E4 phát hiện thay đổi quan hệ giữa hai encoder dù marginal distributions giữ nguyên; E3 bằng zero trong ví dụ đó.
- Float32 cache cho loss/gradient hữu hạn trên test thiếu hạng; không thay thế kiểm tra sai số ở chiều lớn thực tế.
- Lịch sử EMA không giữ graph cũ; evaluation không đổi state.
- Model EMA chỉ giữ tham số trainable và khôi phục weights kể cả eval ném exception.
- Chạy 8 steps liên tục so với 4 + resume + 4: online weights, model EMA và toàn bộ loss state khớp chính xác trên CPU.
- FD API upstream với default covariance N−1 khớp metric NumPy/SciPy gốc.
- Zero-tilt warm-start/EMA khớp FeatureQueue của upstream; FD target dùng raw features.
- Gradient sau detached-FD normalization khớp gradient raw FD chia cho cùng denominator cố định.
- Warm-start khởi tạo mọi cross pair/direction đúng weighted population moments; cache v1 bị từ chối.
- Component mô phỏng kiểm tra freeze/eval mode, gradient qua VAE và phục hồi adapter kể cả teacher thất bại.
- **Diffusers/PEFT thật, weights random kích thước nhỏ:** one-step student khớp ảnh từ pipeline chuẩn; gradient tới LoRA; frozen teacher không đổi khi LoRA thay đổi.

## Phạm vi kiểm tra training

Test resume inject một model tuyến tính nhỏ trực tiếp từ `tests/test_training.py` để kiểm tra checkpoint, optimizer, RNG và EMA mà không tải FLUX. Model này chỉ là test fixture, không có cấu hình hay backend chạy thí nghiệm trong package.

Các test trên không xác nhận chất lượng ảnh hoặc hiệu quả E3/E4 so với E1. Repo chỉ cung cấp cấu hình thí nghiệm `e3.yaml` và `e4.yaml`.

## Chưa kiểm chứng

FLUX.2 klein Base 4B thật, CUDA/BF16, checkpoint trên nhiều GPU, VRAM batch 16, thời gian giải covariance full ở D=2048, CLIPScore, benchmark FID và chất lượng ảnh. Adapter được viết theo interface repo nguồn; pretrained execution cần kiểm tra tại máy của bên tích hợp.
