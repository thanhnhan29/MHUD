# DFS Referee Video Setup (V2) — Neutral Multi-Source Ensemble Analysis

Tóm tắt này mô tả chi tiết cách thức chạy, các nguồn dữ liệu đầu vào, mô hình sử dụng, và phương pháp kết hợp (ensemble) trung lập của file chạy **v2**: `examples/run_dfs_referee_video_private_test_v2.sh` (gọi script `run_dfs_referee_video_v2.py`).

---

## 1. Cách chạy (Execution)

Để thực thi pipeline v2, chạy lệnh sau:
```bash
bash examples/run_dfs_referee_video_private_test_v2.sh
```

### Các thông số cấu hình chính trong script:
*   `--split`: `private_test` (chạy trên tập kiểm thử private).
*   `--max-depth`: `3`
*   `--max-subtasks`: `3`
*   `--video-target-frames`: `16`
*   `--workers`: `4`
*   `--team-name`: `HCMUS-ComeMyWay_dfs_referee_v2`
*   `--overwrite`: Cho phép ghi đè các log đã có.

---

## 2. Các nguồn dữ liệu đầu vào (Evidence Sources - Bổ sung Trident)

V2 kết hợp và đồng hóa **4 nguồn bằng chứng** một cách công bằng:

1.  **Source A (VideoVeritas)**
    *   **Thư mục lấy dữ liệu**: `/raid/hvtham/trident/ntkhoi/VideoVeritas/output_challenge`
2.  **Source B (Old DFS Output)**
    *   **Thư mục lấy dữ liệu**: `/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video`
3.  **Source C (Trident Output - Nguồn mới bổ sung)**
    *   **Thư mục lấy dữ liệu**: `/raid/hvtham/trident/`
    *   **Đặc trưng**: Chứa các file kết quả `mcq.jsonl`, `tfq.jsonl`, `typea_oeq.jsonl`, `typeb_oeq.jsonl` trực tiếp dưới thư mục root của trident. Đây là nguồn dữ liệu ổn định tương đương với đáp án cũ.
4.  **Source D (Detector Ensemble Hint)** (Chỉ áp dụng cho task `typeb_oeq`)
    *   **File lấy dữ liệu**: `/raid/hvtham/trident/TRIDENT_MM26MGC/ensemble_typeb_outputs/private_test/evidence.jsonl`

---

## 3. Mô hình sử dụng (Model Details)

*   **Tên mô hình**: `Qwen3.5-9B`
*   **Đường dẫn cục bộ**: `/raid/hvtham/SoccerNet/Qwen3.5-9B`
*   **Server API**: Chạy qua vLLM cục bộ tại cổng `http://127.0.0.1:22002/v1`

---

## 4. Cách làm và Suy luận đệ quy (DFS Reasoning)

Tương tự v1, V2 sử dụng **DeepfakeDFSAgent** suy luận đệ quy đa tầng (Think -> Decompose -> Subtasks -> Synthesize) kết hợp gửi video thực cho LLM kiểm tra. Sự khác biệt lớn nhất là cách LLM xử lý khối dữ liệu tham khảo đầu vào.

---

## 5. Phương pháp Ensemble (Kết hợp trung lập không trọng số)

Để tránh gây thiên kiến (bias) hay làm nhiễu nhận định của LLM, tất cả các nguồn bằng chứng đều được đưa vào prompt dưới dạng các nguồn đồng cấp, không chứa bất kỳ từ ngữ nào phân biệt mức độ quan trọng (như *strong*, *medium*, *high*, *detector*):

```
=== REFERENCE PREDICTIONS ===
[SOURCE A]
{nội dung dự đoán từ VideoVeritas}

[SOURCE B]
{nội dung dự đoán từ DFS cũ}

[SOURCE C]
{nội dung dự đoán từ Trident mới}

[SOURCE D] (Chỉ áp dụng cho typeb_oeq)
Suggested label: {nhãn gợi ý}.
Decision reason: {lý do}
=== END REFERENCE PREDICTIONS ===

Instruction: We provide multiple reference predictions as context. They should be treated as equal-standing options. Please perform your own independent visual analysis of the video. Analyze the options, check for agreement or discrepancies, and use your visual inspection to decide and produce the final correct prediction.
```

**Nhận xét**: 
*   Việc chuyển sang định dạng trung lập này buộc LLM phải đóng vai trò là "trọng tài thực thụ". Nó phải đọc cả 3 nguồn gợi ý (A, B, C) kèm nhãn phát hiện (D), tự so sánh sự tương đồng hoặc mâu thuẫn giữa các nguồn đó, và dựa hoàn toàn vào quan sát visual của chính nó trên video để đưa ra quyết định cuối cùng.

---

## 6. Thư mục đầu ra độc lập (Output Locations)

Để không ghi đè hay làm ảnh hưởng kết quả của v1, V2 xuất dữ liệu ra các thư mục riêng biệt:
*   **File nộp bài (Submission)**: `/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video_dfs_referee_v2/`
*   **File log chi tiết từng batch**: `starter_kit_outputs/dfs_referee_v2/`
*   **Log suy luận (DFS Traces & Reasoning)**: `starter_kit_outputs/dfs_referee_logs_v2/`
