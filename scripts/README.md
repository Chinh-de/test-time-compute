# Công cụ trong `scripts/`

Chạy từ thư mục gốc của repo. Các script phân tích và xuất dữ liệu chỉ cần CPU (`pip install -r requirements.txt`, cần thêm `math-verify`).

## Chạy trên GPU

| Script | Việc làm | Vào / ra |
|---|---|---|
| `run_gpu.py` | sinh lời giải, chấm PRM, beam, lookahead, greedy; có checkpoint | `configs/*.yaml` → `results/<run>/` |

## Phân tích kết quả 500 câu

| Script | Lệnh | Đọc | Ghi |
|---|---|---|---|
| `analyze_full500.py` | `python scripts/analyze_full500.py` | `results/full500/data/` | `results/full500/*.csv` và 3 hình (độ chính xác, theo độ khó, đổi pretraining lấy test-time, cải tiến beam, phân bổ thích ứng) |
| `analyze_lookahead.py` | `python scripts/analyze_lookahead.py 16 <file1> [<file2> ...]` | file lookahead, gộp theo chỉ số câu `i`; beam cùng chi phí | `results/full500/lookahead_N<N>.csv` |
| `analyze_extras.py` | `python scripts/analyze_extras.py` (khoảng 25 phút vì chấm lại) | `results/full500/data/` | `results/full500/extras_*.csv`: chia độ khó không dính nhau, hiệu chỉnh PRM |
| `analyze.py` | `python scripts/analyze.py --run results/full` | kết quả của `run_gpu.py` | hình và bảng của một lần chạy; `--legacy <thư mục>` đọc pickle cũ |

## Xuất dữ liệu cho demo web

| Script | Lệnh | Đọc | Ghi |
|---|---|---|---|
| `export_web_data.py` | `python scripts/export_web_data.py` (khoảng 20 giây, dùng cache `results/full500/cache/grades.json`) | `results/full500/data/`, các bảng `.csv` của `analyze_full500.py` | `web/public/data/summary.json` (bảng kết quả), `runs.json` (các lần chạy và log), `index.json` (đúng/sai, token của 500 câu × 13 chiến thuật), `q/<i>.json` (chi tiết từng câu, không commit) |

Sau khi xuất: `cd web && npm run build`.

## Phân tích 200 câu đầu (đã chạy trên Kaggle)

`ttc-analysis.py`, `ttc-indep-analysis.py`, `ttc-lookahead-ci.py`, `ttc-sec7-ci.py`: chấm lại bằng math-verify,
khoảng tin cậy bootstrap ghép cặp cho mục 5 (search, lookahead) và mục 7 (đổi pretraining lấy test-time) trên 200 câu.
Dữ liệu vào là kết quả trong `ttc-results/`.
