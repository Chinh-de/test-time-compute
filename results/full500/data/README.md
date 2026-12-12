# Dữ liệu thô (raw data)

Toàn bộ số liệu trong báo cáo được tính từ các file `.jsonl.gz` trong thư mục này (khoảng 14 MB, đã có sẵn trong repo, không cần tải thêm để chạy phân tích).
Các file này do các notebook Kaggle sinh ra (GPU T4 x2). Phần dưới ghi file nào đến từ notebook nào để tải lại bản gốc khi cần.

Đề bài: [`data/math500.jsonl`](../../../data/math500.jsonl), 500 câu MATH-500 (nguồn: [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)).

## Tải bản gốc từ Kaggle

Mỗi notebook có tab **Output** chứa các file bên dưới. Dùng CLI:

```bash
pip install kaggle
kaggle kernels output <người dùng>/<tên notebook> -p <thư mục đích>
```

Notebook cần ở chế độ Public (hoặc được chia sẻ cho tài khoản của bạn).

| File trong thư mục này | Notebook (Kaggle) | Nội dung |
|---|---|---|
| `samples.jsonl.gz`, `prm.jsonl.gz` | [chinhde/ttc-full500-samples](https://www.kaggle.com/code/chinhde/ttc-full500-samples) | 64 lời giải độc lập mỗi câu và điểm PRM từng bước |
| `beam_N4_M2`, `beam_N16_M4`, `beam_N64_M8` | [chinhde/ttc-full500-beam](https://www.kaggle.com/code/chinhde/ttc-full500-beam), [-beam-rev](https://www.kaggle.com/code/chinhde/ttc-full500-beam-rev), [-beam-gap](https://www.kaggle.com/code/chinhde/ttc-full500-beam-gap) | beam search; ba phiên chạy (xuôi, ngược, lấp chỗ thiếu) gộp theo chỉ số câu |
| `greedy_Qwen2.5-{0.5B,1.5B,3B,7B}` | [chinhde/ttc-full500-greedy](https://www.kaggle.com/code/chinhde/ttc-full500-greedy) | giải greedy của bốn model |
| `lookahead_N4_M2_k3` | [bodoict/ttc-lookahead500-n4](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n4) | lookahead k=3, N=4 |
| `lookahead_N16_M4_k3_part1`, `_part2` | [bodoict/ttc-lookahead500-n16](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16) (460 câu), [-n16-tail](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16-tail) (80 câu cuối); hai phần phủ đủ 500 câu | lookahead k=3, N=16 |

## Mô tả từng file

Mọi file là JSON mỗi dòng một câu, nén gzip. `i` là chỉ số câu trong `data/math500.jsonl` (0 đến 499).

| File | Số dòng | Trường | Ghi chú |
|---|---|---|---|
| `samples.jsonl.gz` (7,2 MB) | 500 | `i`, `problem`, `answer`, `level` (1 đến 5), `samples`: 64 × {`text`, `ntok`, `finish`} | model Qwen2.5-0.5B-Instruct, nhiệt độ 0,8, tối đa 1024 token; `finish` là `stop` hoặc `length` (bị cắt) |
| `prm.jsonl.gz` (2,6 MB) | 500 | `i`, `steps`: 64 danh sách điểm PRM theo bước | điểm trong [0, 1] của Skywork-o1-Open-PRM 1.5B; bước tách theo dòng không rỗng; điểm lời giải là điểm bước cuối |
| `beam_N*_M*.jsonl.gz` | 500 | `i`, `tokens` (token sinh ra cho câu), `finals`: các lời giải hoàn chỉnh {`text`, `score`} | `score` là điểm PRM bước cuối; số `finals` thay đổi vì beam dừng khi các nhánh kết thúc |
| `lookahead_*.jsonl.gz` | 500 (N=16: 460 + 80) | như beam | k=3; chi phí N(k+1) lời giải; N=16 gộp theo `i` bằng `scripts/analyze_lookahead.py` |
| `greedy_Qwen2.5-*.jsonl.gz` | 500 | `i`, `text`, `ntok`, `finish` | nhiệt độ 0; để so cùng FLOPs với model lớn |

Chấm đúng/sai không lưu trong file: `scripts/analyze_*.py` chấm lại bằng `math-verify` so với `answer`.
Cách "câu cũ / câu mới": 200 câu đầu (40 mỗi level) dùng khi thiết kế phương pháp, 300 câu còn lại để kiểm tra (`ttc.full500.old_and_new`).

## Dựng lại số liệu từ dữ liệu thô

Mở [`notebooks/reproduce-500.ipynb`](../../../notebooks/reproduce-500.ipynb) hoặc xem [`scripts/README.md`](../../../scripts/README.md).
