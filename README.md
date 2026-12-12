# Tái lập Snell et al. (2024): Scaling LLM Test-Time Compute

| | |
|---|---|
| **Học phần** | Các hệ thống thông minh |
| **Lớp sinh hoạt** | 22T_DT5 |
| **Lớp học phần** | 22Nh10 |
| **Đơn vị** | Khoa Công nghệ Thông tin, Trường Đại học Bách khoa, Đại học Đà Nẵng |
| **Đề tài (bài báo)** | Snell, Lee, Xu, Kumar (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) |
| **Nhóm** | 03 |

**Thành viên**

| Họ và tên | MSSV | GitHub |
|---|---|---|
| Nguyễn Chế Định | 102220223 | [@Chinh-de](https://github.com/Chinh-de) |
| Nguyễn Minh Phúc | 102220246 | [@minucedev](https://github.com/minucedev) |
| Nguyễn Triệu Huy | 102220233 | [@HuyTrieuNg](https://github.com/HuyTrieuNg) |

Đóng góp mã theo từng thành viên: [Contributors](https://github.com/Chinh-de/test-time-compute/graphs/contributors),
[lịch sử commit](https://github.com/Chinh-de/test-time-compute/commits/main).

## Giới thiệu

Tái lập ở quy mô nhỏ Mục 5 (search với process reward model) và Mục 7 (đổi pretraining compute lấy
test-time compute) của bài *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling
Model Parameters*. Mục 6 (revision) không được tái lập.

| | Bài báo | Dự án này |
|---|---|---|
| Model giải | PaLM 2-S* (base, few-shot) | Qwen2.5-0.5B-Instruct |
| PRM | Tự huấn luyện bằng nhãn Monte Carlo | Skywork-o1-Open-PRM-Qwen-2.5-1.5B |
| Dữ liệu | MATH, 500 câu test | MATH-500 (`data/math500.jsonl`) |
| Mẫu mỗi câu để chia độ khó | 2048 | 64 |
| Ngân sách lớn nhất (search) | 256 | 64 |
| Model lớn để so | lớn hơn khoảng 14 lần | Qwen2.5 1.5B, 3B, 7B |

## Cấu trúc

```
configs/    smoke.yaml (5 câu), full.yaml (500 câu)
data/       MATH-500 (nguồn: HuggingFaceH4/MATH-500)
src/ttc/    grading, models, search, analysis, store
scripts/    chạy GPU, phân tích, xuất dữ liệu cho web (xem scripts/README.md)
tests/      chạy được không cần GPU
results/    kết quả, hình, bảng
ttc-results/ kết quả chạy 200 câu (.pkl)
```

## Chạy trên máy cá nhân (không cần GPU)

Cần Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest
python scripts/analyze.py --run results/full
```

Dựng lại số liệu 200 câu:

```bash
python scripts/analyze.py --legacy ttc-results --run results/legacy-200
```

## Chạy thí nghiệm (GPU)

Cần máy có GPU (đã chạy trên Kaggle T4 x2).

```bash
pip install -r requirements-gpu.txt
python scripts/run_gpu.py --config configs/smoke.yaml --stages sample,score,beam_4_2,look1_4_2,greedy
python scripts/run_gpu.py --config configs/full.yaml --stages sample,score,greedy,beam_4_2,beam_4_4,beam_16_4,beam_64_4
```

Bước: `sample` (64 lời giải mỗi câu), `score` (điểm PRM), `greedy` (các model lớn),
`beam_<N>_<M>`, `look<k>_<N>_<M>`. Mỗi bước lưu checkpoint, chạy lại sẽ bỏ qua phần đã xong.
`results/<run>/meta.json` ghi commit, cấu hình, GPU và thời điểm của mỗi lần chạy.

## Kết quả trên 500 câu

Số liệu trong `results/full500/` (dựng lại bằng `python scripts/analyze_full500.py`, khoảng 10 phút trên CPU).
Khoảng tin cậy 95% bằng bootstrap ghép cặp.

| N | Majority | PRM Best-of-N | Beam |
|---|---|---|---|
| 4 | 34,2 | 43,8 | 48,0 |
| 16 | 43,6 | 53,1 | 62,4 |
| 64 | 48,3 | 57,4 | 65,0 |

- Lookahead k=3: N=4 đạt 50,4; N=16 (64 lời giải) đạt 58,4, thấp hơn beam N=64 cùng chi phí 6,6 điểm [−10,6; −2,6].
- Chọn phương pháp theo độ khó (kiểm chứng chéo) không hơn beam đơn thuần.
- Cùng FLOPs, 0,5B không thắng 7B; chỉ thắng 1,5B khi tỉ lệ suy luận/huấn luyện lớn (R=0,16).
- Beam tăng cấp 4→16→64 dừng theo điểm PRM, gộp bỏ phiếu PRM²: +3,3 [1,5; 5,3] ở N trung bình 41 (500 câu, kiểm chứng chéo); +3,0 [0,0; 6,0] trên 300 câu chưa dùng khi thiết kế.
- Chia ngân sách thích ứng theo lợi dự đoán cho Best-of-N: hơn chia đều +1,1 đến +2,3 điểm ở cùng số token, ngân sách 8 đến 32 (kiểm chứng chéo 500 câu).
- Lookahead gộp nhiều file theo chỉ số câu: `python scripts/analyze_lookahead.py 16 <file1> <file2>` (xem docstring trong script).

Khoảng 30 biến thể đã thử trên 200 câu đầu, nên số 500 câu hơi lạc quan; 300 câu còn lại là kiểm tra sạch hơn.
Dữ liệu thô nằm trong `results/full500/data/`; nguồn tải, cấu trúc từng file xem [results/full500/data/README.md](results/full500/data/README.md). Notebook `notebooks/reproduce-500.ipynb` chạy lại toàn bộ phân tích.

## Demo web

```bash
cd web
npm install
npm run dev          # hoặc npm run build rồi mở dist/
```

Một trang: thử thách đọc hai lời giải so với PRM, bảng đáp án (phiếu so với điểm PRM) kèm đọc từng lời giải, đường cong kết quả,
và thanh trượt beam tăng cấp. Dữ liệu dựng bằng `scripts/export_web_data.py`.

## Notebook Kaggle

| Notebook | Nội dung |
|---|---|
| [ttc-full500-samples](https://www.kaggle.com/code/chinhde/ttc-full500-samples) | sinh 64 lời giải mỗi câu và chấm PRM |
| [ttc-full500-beam](https://www.kaggle.com/code/chinhde/ttc-full500-beam) | beam N=4, 16, 64 |
| [ttc-full500-beam-rev](https://www.kaggle.com/code/chinhde/ttc-full500-beam-rev) | beam, phiên chạy các câu cuối |
| [ttc-full500-beam-gap](https://www.kaggle.com/code/chinhde/ttc-full500-beam-gap) | beam, các câu còn thiếu |
| [ttc-full500-greedy](https://www.kaggle.com/code/chinhde/ttc-full500-greedy) | greedy của model 0,5B, 1,5B, 3B, 7B |
| [ttc-lookahead500-n4](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n4) | lookahead k=3, N=4 |
| [ttc-lookahead500-n16](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16) | lookahead k=3, N=16 |
| [ttc-lookahead500-n16-tail](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16-tail) | lookahead N=16, 80 câu cuối chạy song song |

## Nguồn

- Snell, Lee, Xu, Kumar (2024), arXiv:2408.03314.
- Ba hàm chuẩn bị đầu vào PRM trong `src/ttc/models.py` lấy từ
  [SkyworkAI/skywork-o1-prm-inference](https://github.com/SkyworkAI/skywork-o1-prm-inference).
