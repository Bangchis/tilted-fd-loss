# Phương pháp

Với raw feature f_e, fit center/std trên teacher train rồi đặt h_e=(f_e−center_e)/std_e. Chỉ h_e được dùng cho **tilt**; moment và FD được đo trên **raw f_e**, giữ không gian representation của FD-Loss gốc.

Mỗi encoder có 4 random unit vectors v, λ=±τv, cộng λ=0; cố định seed và directions trong training. Với source A và target B:

```text
s_i = λᵀ h_A(x_i)
w_i = softmax_i(s_i)
μ_B = Σ_i w_i f_B(x_i)
M2_B = Σ_i w_i f_B(x_i) f_B(x_i)ᵀ
Σ_B = M2_B − μ_B μ_Bᵀ
```

Teacher targets tính trực tiếp từ features, không suy ra từ một Gaussian global. Covariance cho weighted training dùng population moments, không Bessel correction. E3 chọn A=B, E4 chọn A≠B.

## Tái sử dụng FD-Loss

TFD gọi `compute_frechet_distance_loss` ngay trong `frechet_distance/losses.py`. API upstream vẫn chạy với defaults cũ; TFD bật batched support, ridge εI trên hai covariance và custom first-order VJP của trace square root. Teacher covariance square root được precache.

```text
FD = ||μ_s−μ_t||² + tr(C_s+C_t−2 sqrt(sqrt(C_t) C_s sqrt(C_t)))
C_s=Σ_s+εI, C_t=Σ_t+εI
normalized_FD = FD / (stop_gradient(FD) + norm_eps)
L = Σ_target B mean_(source A, direction k) normalized_FD(A→B,k)
```

Normalization theo `main_fd.py` upstream. Việc trung bình các source/directions giữ tổng scale theo số target encoder: E4 không tự nhân đôi loss chỉ vì có nhiều cặp hơn E3. Giá trị normalized loss thường gần số encoder, nên raw FD được log riêng. `normalization="none"` dành cho kiểm tra toán/ablation.

Với chỉ hướng zero, feature EMA và raw FD khớp nhánh EMA của upstream khi dùng cùng initialization, covariance convention và ridge. TFD không áp dụng N−1 của nhánh feature queue/raw all_feats cho weighted moments. Ridge là lựa chọn ổn định số riêng, cần giữ cố định khi đối chiếu E1.

## Weighted statistics EMA

Upstream lưu μ và M2. TFD mở rộng thành EMA của **Z, Zμ, ZM2**, với Z=mean(exp(s)). Code tính bằng log-sum-exp để tránh overflow và giữ partition mass giữa các batch. Chuẩn hóa lại sau khi trộn rồi mới suy covariance; không EMA trực tiếp covariance.

History detach; current batch giữ gradient qua feature, softmax và Z. Không nhân bù gradient 1/(1−decay). Warm-start khởi tạo toàn bộ directions/pairs từ population student ban đầu, không dùng teacher moments để giả làm student.

## Căn ma trận

Với A dương xác định, gradient của tr(sqrt(A)) là 0.5 A^(-1/2). VJP này tránh backprop eigenvectors khi eigenvalues trùng nhau. Floor eigenvalue 1e-12; đạo hàm zero dưới floor. Không hỗ trợ đạo hàm bậc hai. Default float64 và covariance ridge 1e-4; FD không bị clamp về zero.

## Evaluation

Dùng model EMA LoRA 0.99 sau optimizer updates, tách biệt feature EMA. Feature eval là raw output của official representation wrappers; covariance dùng N−1 và `metrics.compute_fid` upstream. Reference là ảnh teacher giữ riêng. Báo từng encoder, không cộng raw FD khác đơn vị thành một metric chất lượng.

ESS=1/Σw² và effective rank giúp phát hiện tilt quá tập trung hoặc collapse. Nhiều tilts dùng chung samples; chúng không phải nhiều batch độc lập và không đảm bảo khớp toàn bộ distribution.
