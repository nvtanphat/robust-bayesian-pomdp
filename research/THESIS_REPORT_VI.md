# Báo cáo Đồ án: Phóng đại Hiệp phương sai Có Ngưỡng Bất hoạt Dựa trên Đổi mới Chuẩn hóa cho Cảm nhận Chủ động Bền vững trong POMDP Liên tục

**Đơn vị tài liệu chuẩn (Single Source of Truth):** `research/` | **Phương pháp cuối:** `M2_asg_nis_dz`

## 1. Đặt vấn đề & Động lực
Các bộ giải POMDP liên tục dựa trên Sequential Monte Carlo (SMC) như `P3O` (`Abdulsamad2025`) giả định mô hình quan sát danh định $p(z_t \mid s_t) = \mathcal{N}(z_t; \mu(s_t), \Sigma(s_t))$ là chính xác tuyệt đối. Trong thực tế, cảm biến thường gặp nhiễu ngoại lai (outliers), nhiễu đuôi nặng (heavy-tailed), nhiễu lệch pha đột ngột (skewed burst), hoặc sai lệch phương sai kéo dài (scale mismatch). Nghiên cứu này trả lời hai câu hỏi:
1. Tại sao cả bộ lọc Bayes chuẩn (`B0_standard_bayes`), các bộ điều chỉnh tĩnh (`Student-t`, $\beta$-divergence, fixed tempering), lẫn chỉ số thích nghi dựa trên `ESS` đều thất bại hoặc làm suy giảm nghiêm trọng hiệu năng trên dữ liệu sạch khi cảm biến có phương sai phụ thuộc trạng thái $\sigma(s)$ (heteroscedastic active perception)?
2. Liệu cơ chế phóng đại hiệp phương sai nhân quả dựa trên Normalized Innovation Squared (`NIS`) và ngưỡng bất hoạt (`deadzone`) có thể chống sụp đổ dưới nhiễu mà vẫn đạt non-inferiority 5% trên dữ liệu sạch hay không?

## 2. Cơ sở Lý thuyết & Đối chiếu Prior Art (`54` bài báo)
- Tổng quan `54` công trình ([LITERATURE_REVIEW.csv](file:///d:/Hoc-Bayesian/DOAN/research/LITERATURE_REVIEW.csv), đã đọc trực tiếp full-text & appendix `10` nearest prior art): `Bissiri2016`, `Knoblauch2022`, `Boustati2020`, `DuranMartin2024` (`WoLF`), `DelMoral2012`, `Mehra1970/1972`, `Sarkka2009`, `Ozkan2013_MAPF`, `Qiao2026_STVIARKF`, `Abdulsamad2025` (`P3O`), `Tan2026` (`PF-MCTQ`), `Kalif2026`.
- **Phân biệt cơ chế & Tương đương toán học:** Với các hạt $\tilde{s}_t^{(i)}$, phương pháp `M2_asg_nis_dz` giữ nguyên thành phần định thức $-\sum_d \log \sigma_{i,d}$ và chỉ nhân thành phần toàn phương với $\alpha_t \in [0.05, 1]$:
  $$\log w_t^{(i)} = \log w_{t-1}^{(i)} - \frac{\alpha_t}{2}\sum_{d=1}^D \frac{(y_{t,d}-\mu_{i,d})^2}{\sigma_{i,d}^2} - \sum_{d=1}^D \log \sigma_{i,d} - \log Z_t.$$
  Biểu thức này **tương đương đại số** với phép phóng đại hiệp phương sai quan sát $R_t(s) = R(s)/\alpha_t$ (chứ không phải một generalized-Bayes divergence mới). Trong đó:
  - $z_t^2 = \frac{1}{D}\sum_{d=1}^D \frac{(y_{t,d}-\hat{\mu}_{t,d})^2}{\hat{V}_{t,d}}$ sử dụng tổng phương sai tiên đoán theo Luật Tổng Phương sai ($\hat{V}_t = \mathbb{E}[\sigma^2(s)] + \operatorname{Var}(\mu(s)) + \epsilon$).
  - Tracker bất đối xứng $\hat{s}_t$ ($\gamma_{\text{up}}=0.20, \gamma_{\text{down}}=0.50$) kèm **deadzone** $\tau_{\text{slow}}=1.8$ và **cổng nhanh** $\tau_{\text{fast}}=3.0$ giúp $\alpha_t = 1$ (Bayes chính xác) khi cảm biến sạch đi qua vùng chính xác cao.

## 3. Kết quả Thực nghiệm (`G1–G12`, 10 Seeds Kaggle T4)
- **Cơ chế thất bại của ESS & Static Robustifiers (`G5`, `G6`):** `ESS` không tương quan với tỷ lệ sụp đổ belief ($r = -0.072, p = 0.660$) và bác bỏ nhầm `25.4%` quan sát sạch tại dải sáng `LightDark2D`.
- **Kiểm chứng `G12` (`D1–D8`, 88-test Holm-Bonferroni trên mỗi môi trường):**
  - **Non-inferiority 5% trên `clean` (`D7`):** `M2_asg_nis_dz` đạt chuẩn trên cả Return và RMSE ở cả `LightDark2D` (return diff `-0.261`, $p = 0.00875$; RMSE diff `+0.0137`, $p = 2.13\times 10^{-10}$) và `Triangulation` (return diff `+5.24`, $p = 2.52\times 10^{-11}$; RMSE diff `-0.0013`, $p = 6.14\times 10^{-10}$).
  - **Cô lập đóng góp so với `WoLF` (`D8`) và `Abl_no_deadzone` (`D2`):** Trên `LightDark2D`, `B7_wolf_pred` (dùng cùng predictive `z2`) mất `-20.9%` return trên `clean` (`-13.99` vs `M2 = -11.83`, $p_{\text{holm}} = 6.99\times 10^{-3}$) và `Abl_no_deadzone` mất `-15.5%` (`-13.36`, $p_{\text{holm}} = 2.71\times 10^{-3}$).
  - **Chi phí tính toán (Post-JIT `seeds 1..9`):** Sai khác `-0.06%` trên `LD2D` (`1.141s` vs `1.142s`) và `+0.12%` trên `Triangulation` (`1.115s` vs `1.114s`), tức **chi phí phụ trợ không đáng kể**.
- **Kết quả âm tính & Giới hạn trung thực (`Protocol B`, Trade-offs):**
  - Khi retrain `P3O` với `M2` có trạng thái (`Protocol B`, `3` seeds trên `LightDark2D`), `M2` giữ `clean = -11.52` tốt hơn `B1` (`-13.16`) và `B2` (`-16.60`) và dẫn đầu `scale_mismatch_3x` (`-29.00`), **nhưng** `clean` return vẫn giảm **`8.4%`** (so với `B0 = -10.63`) và `light-strip visits` giảm **`49%`** (`0.176 -> 0.090`). Do đó, **không tuyên bố bảo toàn hoàn toàn Active Perception khi retrain**.
  - `M2` **không** thống trị mọi chế độ: `B4`/`B8` dẫn đầu `LD2D persistent 3x/4x/drift` (nhưng vi phạm clean NI); `B2` dẫn đầu `LD2D student_t`; `B0` dẫn đầu `LD2D outlier_20pct`; và trên `Triangulation` (homoscedastic), `B1`/`Abl_no_deadzone` đạt return cao hơn `M2`.

## 4. Kết luận
Nghiên cứu đã hoàn tất tái lập `P3O` (`Track A`), giải thích cơ chế thất bại của `ESS` và các bộ lọc tĩnh/thích nghi không có deadzone trong active perception, và kiểm chứng `M2_asg_nis_dz` như một giải pháp phóng đại hiệp phương sai nhân quả cân bằng giữa hiệu năng sạch và độ bền vững dưới nhiễu.
