# DFS Referee Video Setup (V1) — Weighted Ensemble Analysis

Tóm tắt này mô tả chi tiết cách thức chạy, các nguồn dữ liệu đầu vào, mô hình sử dụng, và phương pháp kết hợp (ensemble) của file chạy **v1**: `examples/run_dfs_referee_video_private_test.sh` (gọi script `run_dfs_referee_video.py`).

---

## 1. Cách chạy (Execution)

Để thực thi pipeline v1, chạy lệnh sau:
```bash
bash examples/run_dfs_referee_video_private_test.sh
```

### Các thông số cấu hình chính trong script:
*   `--split`: `private_test` (chạy trên tập kiểm thử private).
*   `--max-depth`: `3` (Độ sâu tối đa của cây suy luận đệ quy DFS).
*   `--max-subtasks`: `3` (Số lượng nhánh phụ tối đa phân rã trong DFS ở mỗi mức).
*   `--video-target-frames`: `16` (Số frame hình ảnh trích xuất từ video gửi lên LLM).
*   `--workers`: `4` (Số luồng chạy song song để tăng tốc xử lý).
*   `--team-name`: `HCMUS-ComeMyWay_dfs_referee`
*   `--overwrite`: Cho phép ghi đè các log đã có.

---

## 2. Các nguồn dữ liệu đầu vào (Evidence Sources)

V1 kết hợp 3 nguồn bằng chứng (evidence) bên ngoài để hỗ trợ LLM tham chiếu:

1.  **Source 1: Strong Model (VideoVeritas)**
    *   **Thư mục lấy dữ liệu**: `/raid/hvtham/trident/ntkhoi/VideoVeritas/output_challenge`
    *   **Đặc trưng**: Chứa kết quả dự đoán của mô hình VideoVeritas mạnh cho từng task (`mcq.jsonl`, `tfq.jsonl`, `typea_oeq.jsonl`, `typeb_oeq.jsonl`).
    *   **Trọng số trong Prompt**: Được gán nhãn là nguồn có độ ưu tiên cao (`weight: high`).
2.  **Source 2: Old DFS Output**
    *   **Thư mục lấy dữ liệu**: `/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video`
    *   **Đặc trưng**: Kết quả của lần chạy DFS agent trước đó.
    *   **Trọng số trong Prompt**: Được gán nhãn là nguồn có độ ưu tiên trung bình (`weight: medium`).
3.  **Source 3: Detector Ensemble Hint** (Chỉ áp dụng cho task `typeb_oeq`)
    *   **File lấy dữ liệu**: `/raid/hvtham/trident/TRIDENT_MM26MGC/ensemble_typeb_outputs/private_test/evidence.jsonl`
    *   **Đặc trưng**: Nhãn gợi ý (Fake/Real) và lý do đưa ra quyết định của bộ phân loại Deepfake (Detector ensemble).
    *   **Trọng số trong Prompt**: Được gán nhãn là nguồn gợi ý mạnh cho việc gán nhãn (`weight: strong for real/fake label`).

---

## 3. Mô hình sử dụng (Model Details)

*   **Tên mô hình**: `Qwen3.5-9B`
*   **Đường dẫn cục bộ**: `/raid/hvtham/SoccerNet/Qwen3.5-9B`
*   **Server API**: Chạy qua vLLM cục bộ tại cổng `http://127.0.0.1:22002/v1`
*   **Client gọi API**: Sử dụng `SimpleOpenAIHTTPClient` (client viết lại nhỏ gọn, bypass lỗi thiếu module `_ssl` trên môi trường Python cục bộ).

---

## 4. Cách làm và Suy luận đệ quy (DFS Reasoning)

Thay vì chỉ so khớp văn bản tĩnh của các kết quả cũ, script V1 sử dụng quy trình **DeepfakeDFSAgent** suy luận đệ quy trên video thật:
1.  **Think**: LLM nhận video (16 frames dạng ảnh ghép/chuỗi) kèm mô tả task và khối bằng chứng được inject ở cuối prompt.
2.  **Decompose & Subtasks**: Phân rã bài toán thành các phân tích visual (hình ảnh) và temporal (dọc theo trục thời gian) để kiểm tra artifacts/các hiện tượng bất thường.
3.  **Synthesize**: Tổng hợp kết quả từ các bước phân tích sâu để ra kết quả cuối cùng.

---

## 5. Phương pháp Ensemble (Kết hợp có trọng số bias)

Trong V1, prompt inject bằng chứng có cấu trúc như sau:

```
=== EXTERNAL EVIDENCE SOURCES ===
[SOURCE 1: Strong model (VideoVeritas)] weight: high
{nội dung dự đoán từ VideoVeritas}

[SOURCE 2: Old DFS output] weight: medium
{nội dung dự đoán từ DFS cũ}

[DETECTOR ENSEMBLE HINT] weight: strong for real/fake label
Suggested label: {nhãn gợi ý}.
Decision reason: {lý do}
=== END EXTERNAL EVIDENCE ===

Instruction: Use these external evidence sources as additional context alongside your own visual analysis of the video. Your own visual inspection should take priority over external sources. For typeb_oeq, treat the detector hint as a strong default label — only change it if the visible video evidence clearly contradicts it.
```

**Nhận xét**: Cách tiếp cận này định hướng LLM tin tưởng nhiều hơn vào VideoVeritas (`weight: high`) và Detector Hint, chỉ thay đổi nhãn gợi ý nếu quan sát hình ảnh xung đột một cách rõ ràng.

---

## 6. Thư mục đầu ra (Output Locations)

*   **File nộp bài (Submission)**: `/raid/hvtham/trident/TRIDENT_MM26MGC/dfs_submissions/private_test_video_dfs_referee/`
*   **File log chi tiết từng batch**: `starter_kit_outputs/dfs_referee/`
*   **Log suy luận (DFS Traces & Reasoning)**: `starter_kit_outputs/dfs_referee_logs/`
