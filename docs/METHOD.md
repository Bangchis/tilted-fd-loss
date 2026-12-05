# Phương pháp và các lựa chọn số học

Với feature f_e(x), fit **một lần trên teacher train**:

```text
h_e(x) = (f_e(x) - center_e) / max(std_e, 1e-6)
λ_e = {0, +τ v1/||v1||, ..., +τ v4/||v4||, -τ v1/||v1||, ..., -τ v4/||v4||}
```

Không xoay không gian, không giảm chiều, không whitening PCA. Chuẩn hóa từng tọa độ là lựa chọn triển khai rõ ràng để τ dễ điều chỉnh. Giữ cùng chuẩn hóa và cùng λ cho teacher/student trong suốt run. Các encoder có hướng random riêng, seed cố định.

Với source A, target B, direction k:

```text
s_i = λ_A,kᵀ h_A(x_i)
w_i = exp(s_i) / Σ_j exp(s_j)
μ   = Σ_i w_i h_B(x_i)
M2  = Σ_i w_i h_B(x_i) h_B(x_i)ᵀ
Σ   = M2 - μ μᵀ
```

Dùng population covariance, không Bessel correction. Teacher và student tính trọng số riêng trên tập mẫu của mình. Teacher targets được tính từ feature thực; không suy tilted statistics từ giả định Gaussian của mean/covariance gốc.

Teacher covariance và student covariance đều thêm εI trước khi đo Gaussian FD:

```text
FD = ||μ_s - μ_t||² + tr(C_s + C_t - 2 sqrt(sqrt(C_t) C_s sqrt(C_t)))
C_s = Σ_s + εI; C_t = Σ_t + εI
L = average_(A,B,k) [ FD_(A→B,k) / D_B ]
```

E3 chọn A=B (3 cặp); E4 chọn A≠B (6 cặp). λ=0 được giữ cho mỗi cặp. Với chỉ hướng zero, E3/E4 quy về cùng global FD trung bình theo encoder vì E4 lặp mỗi target hai lần. Loss chia theo chiều D_B để encoder nhiều chiều không chiếm ưu thế chỉ vì kích thước.

## Feature statistics EMA

Mỗi batch ước lượng `Z=mean(exp(s))`, `U=Z*μ`, `V=Z*M2`. Cập nhật EMA của **Z, U, V**, sau đó lấy `μ=U/Z`, `M2=V/Z`. Code dùng log-sum-exp và trọng số trộn tương đương để tránh overflow; không tính `exp(s)` trực tiếp.

Điều này giữ đúng khối lượng tilt giữa các batch, khác EMA trực tiếp của các mean đã softmax-normalize. EMA `M2` rồi suy covariance còn giữ phần biến thiên do mean các batch khác nhau. Bước đầu khởi tạo bằng batch student đầu tiên, không dùng teacher để khởi tạo student EMA.

Lịch sử EMA được detach; batch hiện tại giữ graph qua cả features, softmax và Z. Không có straight-through hoặc nhân bù gradient `1/(1-decay)`: đây là gradient thật của objective với history cố định. Decay lớn cũng làm giảm gradient của batch hiện tại; cần giữ lựa chọn này cố định khi ablate.

## Căn ma trận và gradient

Teacher root tính trước bằng eigendecomposition. Với `A = sqrt(C_t) C_s sqrt(C_t)`, đạo hàm `tr(sqrt(A))` là `0.5 A^(-1/2)` khi A dương xác định. Custom first-order VJP dùng công thức này để không backprop qua eigenvector, vốn không ổn định khi eigenvalue trùng nhau; xem [PyTorch eigh](https://docs.pytorch.org/docs/stable/generated/torch.linalg.eigh.html).

Eigenvalue của A được floor tại 1e-12 khi tính trace; đạo hàm bằng zero dưới floor. Covariance ridge mặc định 1e-4 và float64 nhằm tránh chạm floor trong trường hợp thường gặp. Không hỗ trợ đạo hàm bậc hai. Không clamp FD về zero trong loss: giá trị âm rất nhỏ do làm tròn cần được quan sát thay vì che gradient.

## Diễn giải kết quả

Random tilt hữu hạn chỉ kiểm tra một số moment có trọng số; không đảm bảo khớp toàn bộ phân phối hoặc khôi phục mọi mode. ESS=`1/Σw²` phát hiện tilt quá tập trung; effective rank giúp quan sát collapse. Nhiều hướng/cặp dùng chung batch, không tạo thêm mẫu độc lập. E4 tăng số phép giải ma trận, nên cùng số step không đồng nghĩa cùng compute.

Model EMA là EMA riêng trên LoRA trainable, cập nhật sau optimizer; toàn bộ eval dùng model EMA. Feature EMA chỉ phục vụ training statistics. Eval dùng batch mới, không tái sử dụng history để báo loss thấp giả tạo.
