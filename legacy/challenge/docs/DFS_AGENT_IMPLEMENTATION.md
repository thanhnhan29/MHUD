# DFS Agent Implementation Notes

Tài liệu này mô tả những phần đã được xây dựng quanh `DeepfakeDFSAgent` trong
repo `TRIDENT_MM26MGC`: agent DFS, prompt/config, runner video, logging, scoring
realtime, submission output, và các điểm cần chú ý khi tiếp tục phát triển.

## 1. Mục Tiêu Ban Đầu

DFS agent được tạo để thay thế/adapt skeleton agent cũ vốn phục vụ soccer. Mục
tiêu là giữ lại khung recursive reasoning có ích, nhưng loại bỏ toàn bộ logic
SoccerNet/soccer-specific.

Agent mới tập trung vào bài toán TRIDENT video deepfake/artifact checking:

- Type-B OEQ: quyết định `Likely Authentic.` hoặc `Likely Manipulated.`
- Type-A OEQ: mô tả artifact quan sát được.
- MCQ: chọn một hoặc nhiều option `A-E`.
- TFQ: trả lời đúng `True` hoặc `False`.

Các phần soccer đã bỏ khỏi agent DFS:

- Soccer wiki/game database.
- Player detector.
- Soccer foul/action classifier.
- Scoreboard/camera classifier.
- Q1-Q13 soccer hints.

Các khả năng chung được giữ hoặc làm lại theo forensic media:

- Visual/video inspection qua VLM.
- Text reasoning trên evidence tích lũy.
- Temporal grounding.
- Frame selection.
- Reflection/self-check.
- Recursive DFS decomposition.

## 2. File Chính

Các file liên quan trực tiếp:

- `agent/agent_dfs.py`: core DFS agent.
- `agent/config_dfs.py`: config nhỏ cho depth/token/media/tools.
- `agent/prompt_dfs.py`: prompt hiện đang được `agent_dfs.py` import trực tiếp.
- `agent/prompts_dfs_task/`: folder prompt theo task, đã có nhưng hiện tại không phải nguồn import chính của `agent_dfs.py`.
- `run_dfs_video.py`: runner chạy DFS agent trên video track.
- `examples/run_dfs_video_public_val.sh`: chạy song song các task video public validation.
- `examples/run_dfs_video_private_test.sh`: chạy song song các task video private test và validate submission.

Lưu ý quan trọng về prompt hiện tại:

- `agent_dfs.py` đang import từ `agent/prompt_dfs.py`.
- Folder `agent/prompts_dfs_task/` có các prompt tách theo task, nhưng bản hiện tại của `prompt_dfs.py` trên disk là prompt monolithic, không phải barrel export sang folder task.
- Vì vậy nếu muốn chỉnh prompt DFS đang chạy thật, cần kiểm tra `agent/prompt_dfs.py` trước.

## 3. Config DFS

`agent/config_dfs.py` định nghĩa `DFSAgentConfig`.

Default hiện tại:

```python
max_depth = 3
max_subtasks_per_level = 3
thinking_max_tokens = 512
subtask_max_tokens = 512
direct_max_tokens = 512
synthesis_max_tokens = 512
enable_reflection = True
enable_inter_reflection = False
video_target_frames = 16
image_max_size = 1280
allowed_tools = (
    "visual",
    "reasoning",
    "temporal_ground",
    "frame_selection",
    "cut_clip",
    "image_zoom",
    "option_analysis",
    "reflection",
)
```

Ý nghĩa chính:

- `max_depth`: giới hạn số tầng DFS.
- `max_subtasks_per_level`: giới hạn số heavy visual/reasoning subtasks mỗi tầng.
- `*_max_tokens`: giới hạn token cho từng phase.
- `enable_reflection`: tự thêm một subtask reflection nếu planner chưa thêm.
- `video_target_frames`: dùng để tính fps gửi video vào VLM.
- `allowed_tools`: whitelist tool type planner được phép dùng.

Runner có thể override một số config bằng CLI:

- `--max-depth`
- `--max-subtasks`
- `--video-target-frames`
- `--reflection` / `--no-reflection`

## 4. Data Model Trong Agent

`agent/agent_dfs.py` có ba dataclass nhẹ:

### `SubTask`

Mô tả một subtask do planner sinh ra:

- `task_id`
- `role`
- `objective`
- `focus`
- `task_type`
- `media_spec`

`task_type` sẽ map vào `tool_handlers`.

### `SubTaskResult`

Lưu kết quả của một subtask:

- `task`
- `result`
- `depth`

### `ReasoningContext`

Mang toàn bộ context của một item:

- `question`
- `task_type`
- `media_type`
- `media_paths`
- `options_text`
- `item_id`
- `original_item`
- `current_task`
- `accumulated_results`
- `original_media_type`
- `original_media_paths`

Context này cho phép DFS truyền evidence từ các bước trước xuống bước sau.

## 5. Public API

API chính của agent:

```python
process_item(
    item: dict,
    data_root: str | Path | None = None,
    task_type: str | None = None,
) -> str
```

Input `item` có thể là format gần với TRIDENT:

- OEQ: `sample_id`, `media_path`, `prompt`.
- MCQ/TFQ: `question_id`, `question`, `media_path`, `options`.
- Có thể thêm `task_type` để ép task.

Agent xử lý:

1. Infer task type.
2. Extract question/prompt.
3. Resolve media path.
4. Infer media type.
5. Format options.
6. Tạo `ReasoningContext`.
7. Gọi `_reason(ctx, depth=0)`.
8. Normalize final response theo task.
9. Cleanup temp files.

## 6. Luồng DFS Reasoning

Core flow trong `_reason`:

```text
THINK
  -> DIRECT
  -> hoặc DECOMPOSE
       -> EXECUTE subtask 1
       -> EXECUTE subtask 2
       -> ...
       -> REFLECTION nếu bật
       -> SYNTHESIZE
NORMALIZE OUTPUT
```

Chi tiết:

1. Nếu `depth >= max_depth`, agent không decompose nữa mà gọi `_direct_answer`.
2. `_think` gọi LLM text-only để lập plan.
3. `_parse_thinking` đọc XML-like output:
   - `<decision>DIRECT</decision>`
   - hoặc `<decision>DECOMPOSE</decision>`
   - danh sách `<task>...</task>`
4. Nếu direct: gọi `_direct_answer`.
5. Nếu decompose:
   - thêm planning analysis vào accumulated evidence.
   - thêm reflection task nếu `enable_reflection=True`.
   - chạy từng subtask theo thứ tự DFS.
   - gom evidence.
   - gọi `_synthesize` để tạo final answer.

## 7. Tool Registry

Agent có registry:

```python
self.tool_handlers = {
    "visual": self._execute_leaf_task,
    "reasoning": self._execute_leaf_task,
    "temporal_ground": self._execute_temporal_ground,
    "frame_selection": self._execute_frame_selection,
    "cut_clip": self._execute_cut_clip,
    "image_zoom": self._execute_image_zoom,
    "option_analysis": self._execute_option_analysis,
    "reflection": self._execute_reflection,
}
```

Có API để thêm tool mới:

```python
register_tool(name, handler)
```

Handler signature:

```python
handler(task: SubTask, ctx: ReasoningContext, depth: int) -> str
```

Ý nghĩa từng tool hiện tại:

- `visual`: gọi VLM trực tiếp với media.
- `reasoning`: gọi LLM text-only hoặc media tùy context, dùng `_direct_answer`.
- `temporal_ground`: hỏi model tìm timestamp/range liên quan artifact.
- `frame_selection`: hỏi model chọn frame/timestamp đáng xem kỹ.
- `cut_clip`: hiện là phân tích đoạn, chưa physically cut video.
- `image_zoom`: crop ảnh bằng PIL nếu input là image và focus có bbox `x1,y1,x2,y2`; với video thì trả instruction/fallback.
- `option_analysis`: so option/TF claim với evidence đã tích lũy.
- `reflection`: self-check false positives, missed evidence, output format.

## 8. Media Handling

Agent gửi media vào OpenAI-compatible VLM message format:

```json
{
  "type": "video_url",
  "video_url": {
    "url": "file:///path/to/video.mp4",
    "fps": "...",
    "max_pixels": "..."
  }
}
```

Với image:

```json
{
  "type": "image_url",
  "image_url": {
    "url": "file:///path/to/image.jpg"
  }
}
```

Video fps được tính trong `_compute_video_fps`:

- Đọc metadata bằng OpenCV.
- Tính duration.
- `fps = video_target_frames / duration`.
- Clamp trong khoảng `0.5` đến `4.0`.
- `max_pixels = 480*854` nếu video ngắn `<= 6s`, ngược lại `360*640`.

Điều này đảm bảo model thật sự nhận `video_url=file://...`, không chỉ text prompt.

## 9. Prompt Và Output Rules

`agent/prompt_dfs.py` định nghĩa:

- `TASK_OUTPUT_RULES`
- `THINKING_SYSTEM`
- `THINKING_USER_TEMPLATE`
- `DIRECT_SYSTEM`
- `DIRECT_USER_TEMPLATE`
- tool-specific prompt templates
- `SYNTHESIS_SYSTEM`
- `SYNTHESIS_USER_TEMPLATE`

Các task output rule hiện tại:

### Type-B OEQ

Yêu cầu final bắt đầu bằng:

- `Likely Authentic.`
- hoặc `Likely Manipulated.`

Sau đó có phần artifact/evidence.

### Type-A OEQ

Yêu cầu mô tả artifact, không ghi label authentic/manipulated.

### MCQ

Yêu cầu output chỉ là chữ cái uppercase cách nhau bằng dấu phẩy, ví dụ:

```text
A,C
```

### TFQ

Yêu cầu output đúng:

```text
True
```

hoặc:

```text
False
```

## 10. Output Normalization

`_normalize_response` ép output về format submission.

### TFQ

- Extract tất cả `true|false`.
- Lấy match cuối.
- Nếu không có thì fallback `False`.

### MCQ

- Nhìn 3 dòng cuối của target.
- Extract letters `A-E`.
- Nếu không có letter thì fallback `A`.

Điểm cần chú ý:

- MCQ normalizer hiện không xử lý special case `E` exclusive thật chặt trong `agent_dfs.py`.
- Runner `_parse_mc_choices` cũng parse chữ cái trong vài dòng đầu để score/log.

### Type-B OEQ

- Tìm label đầu dòng `Likely Authentic` hoặc `Likely Manipulated`.
- Nếu không thấy:
  - nếu text có chữ `manipulated` thì chọn `Likely Manipulated.`
  - ngược lại chọn `Likely Authentic.`
- Ghép label lên đầu response.

Điểm cần chú ý:

- Có một giai đoạn từng thử prompt “evidence trước, final label sau”; runner có parser hỗ trợ `Final label: ...`.
- Nhưng bản `agent/prompt_dfs.py` hiện tại vẫn yêu cầu label line ở đầu.

## 11. Logging Trong Agent

Agent lưu `stage_log`.

Mỗi stage log gồm:

- `item_id`
- `stage`
- `summary`
- `output`
- `media` summary nếu LLM call có media

`media` summary gồm:

- số `image_url`
- số `video_url`
- số text message
- list file paths

Các stage thường gặp:

- `think_d0`
- `subtask_d1_1`
- `subtask_d1_2`
- `synthesize_d0`
- `direct_d...` nếu direct answer

`run_dfs_video.py` dùng `stage_log` để ghi:

- `run.log`: summary từng stage.
- `reasoning.jsonl`: raw reasoning record dạng JSONL.
- `trace.log`: trace dễ đọc cho người dùng.
- `errors.jsonl`: lỗi nếu có.

## 12. Runner Video

File `run_dfs_video.py` chạy DFS agent trên TRIDENT video track.

CLI chính:

```bash
python3 run_dfs_video.py \
  --split public_val \
  --task mcq \
  --data-root /raid/hvtham/trident/data \
  --model /raid/hvtham/SoccerNet/Qwen3.5-9B \
  --server http://127.0.0.1:22002/v1 \
  --workers 2
```

Arguments quan trọng:

- `--split train|public_val|private_test`
- `--task all|typeb_oeq|typea_oeq|mcq|tfq`
- `--workers`
- `--output-root`
- `--submission-dir`
- `--log-dir`
- `--submission-scope all|task`
- `--max-samples`
- `--question-files`
- `--max-retries`
- `--overwrite`
- `--dry-run`
- `--temperature`
- `--top-p`
- `--max-depth`
- `--max-subtasks`
- `--video-target-frames`
- `--reflection` / `--no-reflection`

Runner dùng:

- `starter_kit.blind_data.load_batches`
- `allowed_modalities=["video"]`
- `ThreadPoolExecutor`
- một thread-local `DeepfakeDFSAgent` trong `WorkerState`

## 13. Local vLLM Client

Runner có `SimpleOpenAIHTTPClient`.

Lý do:

- Một số Python env thiếu `_ssl`, khiến official OpenAI client lỗi dù server là HTTP local.
- Client này gọi trực tiếp HTTP `/chat/completions`.
- Interface giữ shape tương tự:

```python
client.chat.completions.create(...)
```

Agent vẫn có `_build_openai_client` dùng official `OpenAI`, nhưng runner truyền `custom_client=SimpleOpenAIHTTPClient(...)`.

## 14. Live Scoring

`run_dfs_video.py` có `LiveScoreTracker`.

Metric realtime theo task:

### Type-B OEQ

- So `parsed_label` với `metadata["label"]`.
- Postfix tqdm:
  - `det`
  - `ok`
  - `bad`

### MCQ

- So `parsed_choices` với `metadata["ground_truth"]`.
- Dùng scoring partial:
  - đúng option được cộng.
  - sai option bị trừ.
  - floor về `0.0`.
- Postfix tqdm:
  - `mcq`
  - `n`
  - `bad`

### TFQ

- So parsed True/False với ground truth boolean.
- Postfix tương tự accuracy.

### Type-A OEQ

- Không live-score được trực tiếp vì cần OEQ artifact evaluator/mapping.
- Postfix: `score=n/a: OEQ-map`.

## 15. Output Files

Rich output:

```text
starter_kit_outputs/<task>/<model>/<split>/<source_file>.jsonl
```

Ví dụ:

```text
starter_kit_outputs/mcq/Qwen3.5-9B/public_val/vid_001.jsonl
```

Submission output:

```text
dfs_submissions/<split>_video/typeb_oeq.jsonl
dfs_submissions/<split>_video/typea_oeq.jsonl
dfs_submissions/<split>_video/mcq.jsonl
dfs_submissions/<split>_video/tfq.jsonl
```

Logs:

```text
starter_kit_outputs/dfs_logs/<model>/<split>/run.log
starter_kit_outputs/dfs_logs/<model>/<split>/reasoning.jsonl
starter_kit_outputs/dfs_logs/<model>/<split>/trace.log
starter_kit_outputs/dfs_logs/<model>/<split>/errors.jsonl
```

Khi chạy bằng script parallel, logs theo task:

```text
starter_kit_outputs/dfs_parallel_logs/<model>/<split>/<task>/console.log
starter_kit_outputs/dfs_parallel_logs/<model>/<split>/<task>/run.log
starter_kit_outputs/dfs_parallel_logs/<model>/<split>/<task>/reasoning.jsonl
starter_kit_outputs/dfs_parallel_logs/<model>/<split>/<task>/trace.log
starter_kit_outputs/dfs_parallel_logs/<model>/<split>/<task>/errors.jsonl
```

## 16. Shell Scripts

### Public validation

```bash
bash examples/run_dfs_video_public_val.sh
```

Default:

- `MODEL=/raid/hvtham/SoccerNet/Qwen3.5-9B`
- `SERVER=http://127.0.0.1:22002/v1`
- `DATA_ROOT=/raid/hvtham/trident/data`
- `WORKERS=2`
- `TASK=all`

Chạy một task:

```bash
TASK=mcq bash examples/run_dfs_video_public_val.sh --overwrite
```

Override worker:

```bash
WORKERS=4 TASK=typeb_oeq bash examples/run_dfs_video_public_val.sh --overwrite
```

### Private test

```bash
bash examples/run_dfs_video_private_test.sh
```

Default:

- `WORKERS=1`
- Sau khi chạy xong sẽ gọi `validate_submission.py`.

## 17. Parallelism

Có hai mức song song:

1. Script `.sh` có thể chạy nhiều task cùng lúc.
2. Mỗi task runner dùng `ThreadPoolExecutor(max_workers=args.workers)`.

Mỗi worker có agent riêng qua thread-local state.

Điểm cần chú ý:

- DFS có nhiều LLM calls cho một item.
- Nếu `workers` quá cao, vLLM sẽ bị spam request và chậm lại.
- Với DFS, `WORKERS=1-2` thường an toàn hơn `4+`.

## 18. Những Thứ Đã Thử Và Quan Sát

Trong quá trình phát triển DFS agent/runner đã phát hiện một số điểm:

- Cần log trace dễ đọc hơn thay vì chỉ JSONL.
- Cần kiểm tra model có nhận video thật không; stage log hiện ghi `video_url` và file path.
- DFS có thể spam nhiều request nếu decompose/reflection nhiều.
- MCQ DFS decomposition thành nhiều option-check có thể chậm và không chắc tốt hơn one-shot.
- Type-B prompt từng bị bias authentic do câu quá conservative; đã có thử nghiệm bỏ/giảm các câu đó trong prompt task folder.
- Việc ép label ở đầu đôi khi làm model quyết định trước rồi giải thích sau; từng thử format `Final label: ...` ở cuối, runner parser vẫn có hỗ trợ.

## 19. Known Issues / Cần Chú Ý

### Prompt source chưa sạch

Hiện có cả:

- `agent/prompt_dfs.py`
- `agent/prompts_dfs_task/*.py`

Nhưng `agent_dfs.py` đang import từ `agent/prompt_dfs.py`. Nếu muốn prompt per-task thật sự là source of truth, cần refactor lại `prompt_dfs.py` thành barrel export từ `prompts_dfs_task`.

### MCQ normalization còn đơn giản

`agent_dfs.py` hiện extract letters từ tail của response và fallback `A`. Nếu output có `A,E`, normalizer không enforce E-exclusive ở core agent.

Runner parse MCQ phục vụ scoring cũng đơn giản.

### DFS request cost cao

Một item có thể gọi:

- think
- nhiều visual subtasks
- reflection
- synthesize

Vì vậy DFS chậm hơn simple one-shot. Nên dùng DFS cho experiment reasoning/logging, không chắc là baseline tốt nhất về throughput.

### `cut_clip` chưa cắt video thật

Tool này hiện chỉ gọi model phân tích segment theo prompt. Chưa có physical clip extraction.

### `image_zoom` chỉ hữu ích cho image

Với video, hiện trả fallback và khuyến nghị dùng temporal/frame selection.

## 20. Cách Thêm Skill/Tool Mới

Để thêm skill mới:

1. Viết handler:

```python
def _execute_new_skill(self, task: SubTask, ctx: ReasoningContext, depth: int) -> str:
    ...
```

2. Register vào `tool_handlers`:

```python
self.tool_handlers["new_skill"] = self._execute_new_skill
```

hoặc dùng:

```python
agent.register_tool("new_skill", handler)
```

3. Thêm `"new_skill"` vào `allowed_tools` trong config.

4. Cập nhật prompt `THINKING_SYSTEM` để planner biết tool mới dùng khi nào.

## 21. Cách Debug Một Item

Chạy nhỏ:

```bash
python3 run_dfs_video.py \
  --split public_val \
  --task typeb_oeq \
  --max-samples 2 \
  --workers 1 \
  --overwrite
```

Sau đó đọc:

```text
starter_kit_outputs/dfs_logs/Qwen3.5-9B/public_val/trace.log
starter_kit_outputs/dfs_logs/Qwen3.5-9B/public_val/reasoning.jsonl
starter_kit_outputs/dfs_logs/Qwen3.5-9B/public_val/run.log
```

Nếu chạy bằng script parallel:

```text
starter_kit_outputs/dfs_parallel_logs/Qwen3.5-9B/public_val/<task>/trace.log
```

Trong `trace.log`, kiểm tra:

- `THINK`: planner direct hay decompose.
- `subtask`: từng skill/tool chạy gì.
- `media=...`: video nào được đưa vào.
- `FINAL`: output cuối.
- `SCORE`: metric realtime tại thời điểm đó.

## 22. Tóm Tắt Ngắn

DFS agent hiện là một recursive forensic VLM agent:

```text
process_item
  -> build context
  -> think
  -> direct hoặc decompose
  -> execute tools
  -> synthesize
  -> normalize
```

Runner video đã hỗ trợ:

- load dataset video qua starter kit,
- chạy multi-thread,
- log reasoning/trace/error,
- live score public validation,
- materialize submission JSONL,
- script public/private test.

Điểm quan trọng nhất khi tiếp tục sửa là xác định lại prompt source of truth:

- Nếu sửa prompt đang chạy ngay: sửa `agent/prompt_dfs.py`.
- Nếu muốn maintain dễ hơn: refactor để `prompt_dfs.py` import từ `agent/prompts_dfs_task/`.
