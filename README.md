# Tái lập Snell et al. (2024): Scaling LLM Test-Time Compute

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
scripts/    run_gpu.py (cần GPU), analyze.py (chỉ CPU)
tests/      chạy được không cần GPU
results/    kết quả, hình, bảng
ttc-results/ kết quả gốc của đợt chạy 200 câu (.pkl)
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

Dựng lại số liệu của đợt chạy đầu (200 câu):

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

## Nguồn

- Snell, Lee, Xu, Kumar (2024), arXiv:2408.03314.
- Ba hàm chuẩn bị đầu vào PRM trong `src/ttc/models.py` lấy từ
  [SkyworkAI/skywork-o1-prm-inference](https://github.com/SkyworkAI/skywork-o1-prm-inference).
