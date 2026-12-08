# Final Research Decision — `robust-bayesian-pomdp`

- **Reviewed By:** Independent Scientific Peer Review Panel (`Reviewer 1: Bayesian ML`, `Reviewer 2: Algorithmic Novelty`, `Reviewer 3: Experimental Rigor`)
- **Date:** `2026-12-08`
- **Track A Decision (Bayesian ML Coursework):** **`MAJOR REVISION`** *(Reframe around Bayesian diagnostics, UQ calibration, and disciplined falsification; fix statistical reporting; `0` GPU hours needed)*
- **Track B Decision (International Scientific Publication):** **`NO-GO`** *(Do NOT write a manuscript on `M2` or `PS-GB-SMC`)*

---

## 1. Tên đề tài phù hợp nhất (Most Appropriate Project Title)

- **Tránh dùng (Gây phản đối / overclaim):** *"Dual-Gate Adaptive Surprise-Gated Generalized Bayesian SMC for Robust Active Perception"* (ngụ ý đóng góp thuật toán suy luận Bayes tổng quát mới).
- **Tên đề tài chính xác, trung thực và phù hợp nhất cho Đồ án Bayesian ML (Track A):**  
  **"Diagnostic and Empirical Analysis of Adaptive & Generalized Bayesian Sequential Monte Carlo Under Observation Misspecification"**  
  *(Tiếng Việt: **Phân tích Cơ chế và Thực nghiệm Các Phương pháp Sequential Monte Carlo Thích nghi và Bayes Tổng quát Dưới Nhiễu Sai Lệch Quan sát**).*

---

## 2. Research Gap đã xác minh (Verified Research Gaps)

Chỉ những khoảng trống sau được chứng minh trực tiếp bằng lý thuyết và thực nghiệm (không ghép keyword):

1. **ESS Blindness Under Uniform Observation Shocks (Prop. 2 + `G5/G6`):** Effective Sample Size (`ESS`) bất biến trước phép dịch cộng hằng số trên log-likelihood, khiến bộ lọc hạt có `ESS/N ~ 0.73–0.86` ngay cả khi posterior sụp đổ hoàn toàn dưới sai lệch phương sai (`scale_mismatch_3x`: collapse `96.8–98.5%`, `cov90 = 0.148–0.207`).
2. **Epistemic / State-Dispersion Dilution in Predictive Innovation (Prop. 3):** Trong bộ lọc phi tuyến có độ phân tán trạng thái dự báo $v_t^{\text{state}} > 0$, thống kê `NIS` dự báo bị pha loãng theo $\mathbb{E}[z_t^2] = 1 + (c^2 - 1)\bar{\rho}_t < c^2$, gây thiếu nhạy dưới sai lệch tỷ lệ kéo dài (`scale_3x/4x`, `G11 cov90 = 0.578`). Tuy nhiên việc bù trực tiếp $v_t^{\text{state}}$ (`M3` / Prop. 6) thất bại do bùng nổ phương sai tỷ lệ $\bar{\rho}_t^{-2}$ (`M3 NO-GO`).
3. **Heteroscedastic Clean–Robustness & Dual-Control Trade-off (Prop. 4 + `G9`/`G12`):** Khi mô hình quan sát phụ thuộc trạng thái ($\sigma(s)$ thay đổi theo vị trí), tempering toàn bộ likelihood ($\alpha_t(\ell_{\text{quad}}+\ell_{\text{det}})$) hay $\beta$-divergence cố định (`B3_beta_div`) đều phạt các vùng có độ chính xác cao trên dữ liệu sạch, còn việc huấn luyện lại policy bên trong các bộ lọc chống nhiễu (`G9 Protocol B`) làm suy giảm hành vi chủ động thu thập thông tin.

---

## 3. Các đóng góp thực sự có thể bảo vệ (Defensible Contributions)

1. **Phân tích giải tích có chứng minh (`Propositions 1–5` trong `MATHEMATICAL_DERIVATION.md`):**
   - Bất biến chuẩn hóa của `ESS` (Prop. 2).
   - Công thức pha loãng `Epistemic Dilution` cho predictive NIS (Prop. 3).
   - Khác biệt log-odds $\!-(1-\alpha_t)\log(|R_i|/|R_j|)^{1/2}$ giữa covariance scaling và full likelihood tempering dưới quan sát heteroscedastic (Prop. 4).
   - Chặn tốc độ hồi phục 5 bước của EMA bất đối xứng và ranh giới $\alpha_{\min}=0.05 > 0$ (Prop. 5).
2. **Đánh giá Calibration & Uncertainty Quantification (`G8` / `G11`):** Đo lường có hệ thống `RMSE`, `CRPS`, `Energy Score`, $W_1$ (so với `Oracle_M2048`) và `cov90` trên mô hình state-space heteroscedastic (`10` seeds).
3. **Bản đồ đánh đổi thực nghiệm có kiểm soát trên `P3O` (`G12`, `10` seeds, `88`-test Holm):** Đặc tả rõ điểm hoạt động của `M2_asg_nis_dz` như một baseline *causal covariance-scaled SMC* — bảo toàn `clean` tốt hơn `B7_wolf_pred` và `Abl_no_deadzone` dưới policy đóng băng, vượt `B0` trên `student_t`/`scale`/`burst`/`drift`, đồng thời **thất bại** trước `B4`/`B8` ở `3x/4x/drift`, trước `B2` ở `Student-t`, trước `B0` ở `LD2D outlier_20pct`, và suy giảm active sensing khi retrain (`G9 Protocol B`).
4. **Ba nghiên cứu bác bỏ giả thuyết có kỷ luật (`M3`, `M4`, `PS-GB-SMC` — `NO-GO`):** Chứng minh thực nghiệm (kèm sửa bug `M2`/`B8` và so sánh công bằng `512` particles cho `PS-GB-SMC`) vì sao cả bù phương sai (`M3`), điều biến ngưỡng nhạy policy (`M4`), và CRPS-DMA trên $\beta$-SMC (`PS-GB-SMC`) đều chưa vượt qua được rào cản thực nghiệm so với các baseline đơn giản hơn.

---

## 4. Các Novelty Claims PHẢI loại bỏ (Prohibited Claims)

1. **KHÔNG tuyên bố `M2_asg_nis_dz` là thuật toán suy luận Bayes mới hoặc Generalized Bayes mới:** Về bản chất toán học, `M2` là **causal plug-in scalar covariance inflation** $R_t(s) = R(s)/\alpha_t$ (`Mehra1970`) kết hợp ngưỡng deadzone (`Zheng2018_RAUKF`) và EMA bất đối xứng (`Ozkan2013_MAPF`).
2. **KHÔNG tuyên bố tính mới về deadzone hay predictive NIS:** Đã có `Zheng2018_RAUKF`, `WoLF-TMD` (`DuranMartin2024`), và `Wang2026_EMU_AMCPF`.
3. **KHÔNG tuyên bố `M2` vượt trội `RAUKF`, `MAPF`, `EMU-AMCPF`, hoặc `WoLF` gốc:** Chưa chạy đối chứng trực tiếp code gốc của các phương pháp này (`B7_wolf_*` chỉ là biến thể đơn giản hóa trên SMC).
4. **KHÔNG tuyên bố bảo toàn active perception khi retrain (`G9 Protocol B`):** Kết quả `3` seeds ghi nhận `-8.4%` clean return và `-49%` light-strip visits (kèm nhiễu bimodal `seed=0`).
5. **KHÔNG tuyên bố `G12` clean non-inferiority là kiểm chứng độc lập hoàn toàn (held-out):** Vì `tau_slow = 1.8` được chọn sau khi quan sát `LD2D` (`G7`, `seeds 0..2`), còn `G12` chạy trên cùng môi trường và bao gồm `seeds 0..9`.
6. **KHÔNG tuyên bố `PS-GB-SMC` là thuật toán mới hoặc giải quyết tốt hơn `M2`/`B0`:** Đã xác nhận `NO-GO` trên cả hai phương diện novelty (`DMA` + `FBP` + `Beta-SMC`) và benchmark `512` particles.

---

## 5. Rủi ro bị giảng viên phản đối (Coursework Defense Risks)

1. **Giảng viên hỏi bản chất Bayes của `M2`:** *"Đâu là prior, likelihood, posterior cho hệ số nhiễu trong `M2`?"* — Nếu bảo vệ theo hướng "thuật toán Bayes mới", rất dễ bị bác bỏ vì `M2` là quy tắc plug-in heuristic dùng 6 hằng số (`3.0, 1.8, 0.2, 0.5, 25, 0.05`).
2. **Chất vấn về Calibration (`G11 cov90 = 0.578` ở `scale_3x`):** Giảng viên có thể chỉ ra `M2` bị under-coverage nặng dưới sai lệch phương sai kéo dài.
3. **Dùng sai thuật ngữ "epistemic variance" (`epi_var`):** Dễ bị bắt bẻ vì $v_t^{\text{state}}$ là độ phân tán hậu nghiệm/dự báo của trạng thái ẩn, không phải bất định tham số mô hình.
4. **Thống kê `Triangulation` bị méo bởi `seed=4` (`-5914`):** Tỷ lệ sai số chuẩn và biên NI `33.31` trong `g12_stats_summary.json` bị phóng đại giả tạo bởi 1 seed phân kỳ.

---

## 6. Rủi ro bị reviewer reject (International Paper Rejection Risks)

1. **Fatal — Algorithmic Novelty (`2.7/10`):** Reviewer chuyên ngành sẽ đánh rớt ngay vòng đầu vì `M2` là tổ hợp kỹ thuật của prior art (`Mehra1970`, `Zheng2018`, `Ozkan2013`, `Wang2026`), còn cả 3 hướng mở rộng có tính Bayes sâu hơn (`M3`, `M4`, `PS-GB-SMC`) đều đã `NO-GO`.
2. **Fatal — Non-Dominant Empirical Results:** `M2` thua có ý nghĩa thống kê trên `6/8` điều kiện `LD2D` và `5/8` điều kiện `Triangulation` trước `B0`/`B2`/`B4`/`B5`/`B8`/`Abl_no_deadzone`.
3. **Fatal — Missing Upstream Baselines & Tuning Overlap:** Thiếu thực nghiệm trực tiếp với `RAUKF`, `MAPF`, `EMU-AMCPF`, và `G12` đánh giá trên chính benchmark `G7` dùng để chỉnh ngưỡng `1.8`.

---

## 7. Danh sách vấn đề bắt buộc xử lý (Mandatory Action List)

### Trước khi bảo vệ Đồ án Bayesian ML (`Track A` — Chi phí `0` GPU hours):
1. **[Bắt buộc - Đúng đắn khoa học]** Tách riêng báo cáo `Triangulation` `9/10` seeds hội tụ (`0..3, 5..9`) và kiểm định phi tham số Wilcoxon/median/IQR khỏi `seed=4` (`-5914`) trong phân tích thống kê (`0` GPU, chỉ xử lý lại JSON `G12` hiện có).
2. **[Bắt buộc - Đúng đắn khoa học]** Sửa cách gọi `epi_var` trong tài liệu/slide thành **state-prediction dispersion** (phân biệt rạch ròi với parameter epistemic uncertainty), và công bố rõ `G7->G12` tuning overlap + `n=3` confounding ở `G9 Protocol B`.
3. **[Bắt buộc - Bảo vệ đóng góp]** Chỉnh framing toàn bộ báo cáo đồ án (`THESIS_REPORT_VI.md`, slide bảo vệ, `README.md`) theo đúng tên đề tài mới tại Mục 1: đặt **chẩn đoán cơ chế (Prop. 2–4, `G5/G6`), Bayesian posterior calibration (`G8/G11`), đánh đổi clean–robustness có kiểm soát (`G12`), và 3 ca bác bỏ giả thuyết (`M3/M4/PS-GB-SMC`)** làm trọng tâm; xem `M2` như phương pháp tham chiếu plug-in thực nghiệm thay vì "đột phá thuật toán".

---

## 8. Quyết định cuối cùng: Có nên viết Manuscript hay không?

**KHÔNG (`NO-GO` cho việc viết manuscript quốc tế).**

- **Track A (Đồ án môn Bayesian Machine Learning):** **`MAJOR REVISION`** — Không cần chạy thêm GPU hay bịa thêm thuật toán; chỉ cần thực hiện 3 sửa đổi bắt buộc về framing và thống kê ở Mục 7 để biến dự án thành một đồ án **chẩn đoán và thực nghiệm Bayesian SMC** chặt chẽ, trung thực và đủ sức bảo vệ trước giảng viên.
- **Track B (Bài báo khoa học quốc tế):** **`NO-GO`** — Dừng viết `MANUSCRIPT_DRAFT.md` cho công bố quốc tế dựa trên `M2` hoặc `PS-GB-SMC`. Một bài báo xây trên thuật toán `M2` (novelty `2.7/10`, thua trên `6/8` regime `LD2D`, `G7->G12` leakage, `G9` mất `49%` active sensing) hoặc `PS-GB-SMC` (`NO-GO` kép) không đủ cơ sở khoa học để vượt qua bình duyệt quốc tế. Chỉ nên giữ các bài học thực nghiệm dưới dạng **báo cáo đồ án / technical report nội bộ**.
