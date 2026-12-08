# Deep Learning Research Skill

Skill chuyên cho nghiên cứu có huấn luyện/fine-tune/đánh giá neural networks: Computer Vision, ảnh y tế, NLP, Speech/Audio, Time Series, VLM/Multimodal và các lĩnh vực deep learning khác. Bao gồm cả nghiên cứu chỉ đánh giá hoặc phương pháp inference-time (VLM/LLM evaluation, verifier, test-time method). Mục tiêu cuối: một paper thật, mọi claim đều truy được về nguồn đã kiểm chứng hoặc artifact đã lưu.

## Sử dụng

Giữ nguyên thư mục `deep-learning-research` (gồm `SKILL.md`, `references`, `templates`, `scripts`) và đặt vào thư mục skills mà agent của bạn hỗ trợ (ví dụ với Claude Code: `.claude/skills/` trong project hoặc `~/.claude/skills/`), hoặc cung cấp `SKILL.md` cùng các file tham chiếu cho agent. Gói này không tự cài đặt hay chạy training.

Ví dụ lệnh:

> Áp dụng skill deep-learning-research cho dự án hiện tại. Đọc research/STATE.md, kết quả, repo và cấu hình đã có. Xác định gate đang đứng, kiểm tra tài nguyên còn thiếu và chọn một thực nghiệm có giá trị thông tin cao nhất. Giới hạn 1 T4 16 GB, tổng pilot 8 giờ. Không train thêm nếu chưa vượt gate cần thiết. Báo GO/NO-GO/INCONCLUSIVE/BLOCKED kèm bằng chứng.

> Áp dụng skill deep-learning-research để tìm research gap trong medical image segmentation. Sinh 8–15 ý tưởng từ failure đã công bố, limitations và review OpenReview, chấm điểm theo rubric, chọn tối đa 3 hướng để đọc sâu. Không bắt đầu training trước khi tái lập baseline và khóa pilot.

> Áp dụng skill deep-learning-research để viết bản thảo paper từ research/paper/claims.csv cho [venue]. Kiểm tra refs.bib bằng scripts/verify_bib.py, sinh bảng từ metrics.json, rồi chạy internal review độc lập.

> Áp dụng skill deep-learning-research để audit paper và các run hiện tại. Kiểm tra leakage, fairness, ablation, statistical validity, số liệu và claim-to-evidence. Không tự sửa kết quả đo hoặc chạy lại toàn bộ thí nghiệm.

## Nội dung

- `SKILL.md`: bảng định tuyến nhanh theo tác vụ (`Quick Routing`), quy tắc bắt buộc + `Red Flags` (§0), hợp đồng chế độ & quyền hạn (`research-modes.md`), cấu trúc lưu trạng thái dự án & mốc báo cáo GVHD (§1), 8 cổng `G0–G7` (§2), ngân sách/T4/inference-time (§3), 5 trạng thái quyết định & xác minh trước bàn giao (§4) và script đi kèm (§5).
- `references/research-modes.md`: chọn phạm vi làm việc (`QUICK`, `SURVEY`, `IDEATION`, `REPRODUCTION`, `EXPERIMENTAL`, `AUDIT`, `MANUSCRIPT`) và nguyên tắc xin quyền tường minh.
- `references/paper-reading.md`: đọc paper ba lượt, truy vết công thức → code/config, đọc bảng/ablation, kiểm chứng novelty, công cụ tra cứu (Semantic Scholar, arXiv, OpenAlex, Crossref, DBLP, OpenReview, Hugging Face).
- `references/literature-review.md`: quy trình làm bài tổng quan / Survey / Related Work hoàn chỉnh (tiêu chí inclusion/exclusion, PRISMA 2020, liên kết preprint–bài chính thức tránh đếm trùng, tổng hợp theo taxonomy/chủ đề, đánh giá chất lượng thực nghiệm AI/CS, phân loại gap).
- `references/idea-generation.md`: nguồn sinh research gap có bằng chứng, các anti-pattern hay bị reviewer từ chối, idea card, rubric chấm điểm, chọn venue theo độ mạnh bằng chứng.
- `references/method-development.md`: phát triển phương pháp từ lỗi đo được sang can thiệp có thể phản chứng (`H1, H2, confound H0` + *Candidate card*).
- `references/experimental-integrity.md`: checklist kỹ thuật và thống kê.
- `references/training-protocol.md`: thang training L0–L7 (unit test → data audit → single batch → overfit tập nhỏ → short training → pilot so baseline → full training → đánh giá độc lập), mỗi bậc có tiêu chí qua và artifact; quy tắc config, seed, logging, checkpoint/resume, fine-tune pretrained, tối ưu T4.
- `references/training-debugging.md`: chẩn đoán theo triệu chứng (loss không giảm, NaN/Inf, explosion, module chết, collapse, overfit, val kém, val tốt bất thường, OOM, chậm, baseline không tái lập), kèm đoạn code kiểm tra đã chạy thử.
- `references/math-to-code.md`: công thức paper → tensor/shape → bản tham chiếu → PyTorch vector hóa → test tương đương và gradcheck; numerical stability, broadcasting, quy ước mask của PyTorch, chi tiết theo domain.
- `references/experiment-design.md`: Minimum Decisive Experiment, fairness matrix, các control bảo vệ claim, thiết kế ablation, số seed cần thiết, chia ngân sách, pre-mortem.
- `references/advanced-evaluation.md`: khoảng tin cậy và đánh giá cho metric không cộng tính (`mAP`, `Macro-F1`, `AUROC`, `ECE`) và thiết kế đa seed/OOD.
- `references/research-recovery.md`: phục hồi có giới hạn khi một cổng thất bại hoặc pilot hụt mục tiêu, giữ nguyên artifact gốc.
- `references/paper-writing.md`: G7: loại claim và bằng chứng cần có, viết từng phần, bảng/hình sinh từ artifact, trích dẫn, internal review, checklist trước khi nộp, rebuttal.
- `templates/`: `STATE.md`, `research_config.yaml`, `field_map.md`, `advisor_report.md`, `search_ledger.csv`, `literature_matrix.csv`, `paper_evidence_card.md`, `survey_outline.md`, `pilot_protocol.md`, `run_ledger.csv`, `claim_evidence_matrix.csv`, `internal_review.md`.
- `tests/` & `evals/`: 15 regression test offline (`tests/test_regressions.py`) và 11 tình huống eval hành vi agent (`evals/cases/*.json`).
- `scripts/` (Python 3.9+; chỉ `paired_bootstrap.py` cần numpy):
  - `verify_bib.py`: kiểm tra từng mục BibTeX có thật không (DOI/arXiv/Semantic Scholar/DBLP), báo VERIFIED/PARTIALLY_VERIFIED/CHECK/MISMATCH/NOT_FOUND/ERROR. Chạy `--selftest` trước để chắc chắn có mạng.
  - `s2_search.py`: tìm kiếm và snowballing (references/citations) qua Semantic Scholar, ghi CSV đã khử trùng lặp và ghi vào search ledger.
  - `paired_bootstrap.py`: khoảng tin cậy bootstrap cặp theo nhóm độc lập (speaker/bệnh nhân...), hỗ trợ metric dạng tỉ lệ như WER tổng corpus.

Chạy bộ regression test offline bằng `python -m unittest discover -s tests -v` (cần numpy). Các API thật chưa được xác nhận trong lần cập nhật này; hãy chạy `verify_bib.py --selftest` trên máy có mạng để xác nhận API thật.

Các mặc định T4/20 GB/8 giờ có thể thay đổi theo dự án. Không áp dụng cứng yêu cầu tiếng Việt, oracle, root cause hay số seed cho mọi bài toán. Skill hỗ trợ quyết định đầu tư và viết paper trung thực, không đảm bảo cải thiện metric hoặc paper được chấp nhận.

## Thay đổi so với bản trước

- Thêm mục 0 "Non-negotiable rules": không bịa paper/trích dẫn/số liệu, không trích số từ trí nhớ, bảng số sinh từ artifact, khóa các phân tích test confirmatory trước khi truy cập, công khai việc dùng AI theo quy định venue.
- Thêm lưu trạng thái dự án trong file (`research/STATE.md`...) để agent resume qua nhiều phiên.
- G0: thêm bước sinh ý tưởng rộng rồi lọc (`idea-generation.md`); trước đây chỉ có lọc, không có cách sinh gap.
- Thêm G7 viết paper, internal review độc lập, chuẩn bị nộp bài (`paper-writing.md`); trước đây skill dừng ở "paper evidence".
- Hỗ trợ nghiên cứu inference-time/VLM/LLM evaluation (version prompt, decoding, parser, kiểm định LLM-judge); description cũ có thể loại nhầm loại nghiên cứu này.
- Lưu ý thực tế cho T4/Kaggle/Colab: fp16 thay vì bf16, không có FlashAttention-2, checkpoint và resume khi session bị ngắt.
- Bổ sung các template trước đây được nhắc tới nhưng không có (search ledger, claim-to-evidence matrix); ghi chú Papers with Code đã ngừng hoạt động từ 7/2025.
- Description thêm từ khóa tiếng Việt và các tác vụ viết paper để skill được kích hoạt đúng lúc.

Đợt 2 (theo góp ý review):
- Thêm 4 reference: `training-protocol.md`, `training-debugging.md`, `math-to-code.md`, `experiment-design.md`, nối vào từng gate trong SKILL.md.
- Minimum Decisive Experiment thành quy tắc bắt buộc số 8; template pilot có "decision card" và pre-mortem; run ledger thêm cột `decision_question`, `ladder_level`.
- Training là trọng tâm chính trong description và chiến lược; vẫn giữ hỗ trợ nghiên cứu evaluation-only/inference-time vì một số đề tài (benchmark, verifier) không cần train.
- Không thêm `research-strategy.md` riêng vì sẽ trùng `idea-generation.md` và các gate; thay bằng bảng "Strategy at a glance" trong SKILL.md.
- Code chỉ giữ ở những việc agent không tự làm đúng được: tra trích dẫn thật, thống kê theo nhóm, lấy citation graph. Kiểm tra training nằm dưới dạng đoạn code mẫu trong tài liệu.

Đợt 3 (mục tiêu: agent làm việc như một nghiên cứu sinh chuyên nghiệp):
- Thêm §1a trong SKILL.md: người dùng là thầy hướng dẫn, agent tự làm trong từng gate nhưng dừng ở 6 mốc quyết định với báo cáo có bằng chứng, các phương án và đề xuất; có field map tích lũy hiểu biết qua các phiên; có sổ thí nghiệm ghi cả thất bại; kiểm tra bị trùng ý tưởng (scoop check) khi quay lại sau thời gian dài, trước khi khóa protocol và trước khi nộp; tự rút kinh nghiệm sau mỗi gate; phản biện bằng bằng chứng.
- Thêm template `field_map.md`, `advisor_report.md`; checklist trước khi nộp bài có thêm scoop check.

Đợt 4 (tối ưu cấu trúc skill theo chuẩn `writing-skills` & tham khảo `academic-writing-suite`):
- Chuẩn hóa `description` trong `SKILL.md` theo Skill Discovery Optimization (bắt đầu bằng "Use when...", dưới 500 ký tự, chỉ nêu điều kiện kích hoạt, không tóm tắt quy trình).
- Tái cấu trúc `SKILL.md` theo Progressive Disclosure: gọn hơn ~65% số từ, bỏ lặp lại chi tiết đã có trong `references/`, hợp nhất bảng chiến lược với cổng G0–G7, thêm mục `When NOT to use`, bảng `Quick Routing` cho tác vụ đơn lẻ và mục `Bundled Scripts`.
- Chuẩn hóa đường dẫn tham chiếu trong `references/paper-reading.md` về dạng tương đối từ gốc skill (`templates/...`).

## Phiên bản 1.1.0

Giữ nguyên workflow G0–G7/L0–L7; bổ sung `research-modes.md`, `method-development.md`, `research-recovery.md`, `advanced-evaluation.md` và template `research_config.yaml` để chọn phạm vi/quyền tự chủ. `verify_bib.py --strict` chặn mọi trạng thái chưa VERIFIED; VERIFIED chỉ xác nhận tiêu đề gần đúng, họ tác giả đầu và năm (±1), không thay thế kiểm chứng toàn bộ metadata hoặc nội dung. Bootstrap từ chối dữ liệu thiếu theo mặc định; dùng `--drop-missing` chỉ khi đã xác định quy tắc loại mẫu, và không dùng script mean/ratio để thay thế mAP/AUROC/macro-F1 toàn tập. Khử trùng lặp theo identifier ổn định; preprint/bản xuất bản có ID khác nhau vẫn cần đối chiếu thủ công.

- Cài đặt: giữ thư mục skill nguyên vẹn trong `.claude/skills/` hoặc `.agents/skills/` (Codex); kiểm tra hỗ trợ của host. Không tự cấp quyền chạy job hay gọi API.
- Kiểm thử: `python -m pip install numpy` rồi `python -m unittest discover -s tests -v`.
- `evals/` chứa tình huống synthetic và giao thức so sánh agent có/không skill; **chưa có kết quả benchmark LLM**.
- Xem `CHANGELOG.md` và `REFERENCES.md` để biết thay đổi và nguồn cảm hứng. CI đã được cấu hình, chưa chạy trên GitHub. License chưa được chọn.
