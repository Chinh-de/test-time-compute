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

## Phân công công việc

Phần lớn thí nghiệm chạy trên Kaggle (GPU T4 x2 hoặc CPU), nên mỗi việc dưới đây dẫn tới notebook tương ứng.
Có hai đợt chạy: đợt 1 trên 200 câu đầu của MATH-500 (Huy chạy thử nghiệm ban đầu, Phúc phân tích tiếp), đợt 2 trên đủ 500 câu (Định chạy và phân tích, Huy tổng hợp kết quả cho báo cáo).

### Nguyễn Triệu Huy ([@HuyTrieuNg](https://github.com/HuyTrieuNg)): chạy thử nghiệm ban đầu trên 200 câu, tổng hợp kết quả cuối trên 500 câu

Kết quả thô của đợt này nằm trong `ttc-results/` (.pkl).

| Phần việc | Notebook Kaggle (tài khoản `huychieu`) | Bản tải về |
|---|---|---|
| Mục 5: search với PRM. Beam search cấu hình (N, M), thử cả M=4 và M=√N, chia thành 3 phiên bản chạy: (4, 2), (4, 4), (16, 4); (64, 4); (64, 8) | [test-time-compute-demo](https://www.kaggle.com/code/huychieu/test-time-compute-demo) | `notebooks/test-time-compute-demo.ipynb` |
| Mục 7: đổi pretraining lấy test-time compute | [pretrain-vs-test-time](https://www.kaggle.com/code/huychieu/pretrain-vs-test-time) | `notebooks/pretrain-vs-test-time.ipynb` |
| Vẽ hình | [plot-test-time-compute](https://www.kaggle.com/code/huychieu/plot-test-time-compute) | `notebooks/plot-test-time-compute.ipynb` |

Tổng hợp kết quả cuối cho báo cáo, trên 500 câu (không có link Kaggle, chạy trực tiếp từ repo):

| Phần việc | Notebook | Kết quả |
|---|---|---|
| Ablation trên 500 câu: cách gộp đáp án, độ khó, AUROC của PRM, mức trùng dự đoán | `notebooks/ablation-aggregation-difficulty.ipynb` | `results/ablation500/` (các file `.csv`, `fig_aggregation.png`, `fig_co_predicted.png`) |
| So sánh với bài báo, các hình 1 đến 6 cho báo cáo | `notebooks/summary-vs-paper.ipynb` | `results/summary/` (`paper_comparison.csv`, `fig1` đến `fig6`), `report/hinh1-*.png`, `report/hinh5-*.png` |

### Nguyễn Minh Phúc ([@minucedev](https://github.com/minucedev)): bổ sung phân tích trên 200 câu: khoảng tin cậy, độ khó độc lập, so sánh với model lớn, lookahead

- Mã: `scripts/ttc-*.py` (chạy trên Kaggle CPU, mỗi script 1 đến 2 phút), `notebooks/ttc-lookahead.ipynb`.
- Kết quả, bảng, hình và nhận xét (mỗi thư mục có README riêng): `results/section5/` (search với PRM), `results/section7/` (so sánh với model lớn), `results/lookahead/`.
- Chạy trên Kaggle, tài khoản `minucelowcode`.

Kết quả chính trên 200 câu (khoảng tin cậy 95%, bootstrap ghép cặp theo câu hỏi):

- Best-of-N hơn majority 8,7 đến 12,2 điểm ở mọi N từ 2 trở lên. Chọn phương pháp theo độ khó, bin chia bằng 128 mẫu độc lập: 71,9% ở N=16, hơn Best-of-N ở N=64 (65,5%) nhưng chưa hơn beam M=8 cố định (75,1% so với 76,5% ở N=64).
- So sánh với model lớn cùng FLOPs (R là tỉ lệ token suy luận trên token huấn luyện): 0,5B kèm search thắng 1,5B khi R=0,16 (+11,8 [+6,3; +17,4]) và thua 7B ở mọi R (−9,4 đến −10,3).
- Lookahead k=3 thua beam khi tính cùng chi phí (−10,8 và −7,5). Beam N=16 chạy lại 3 lần cho 71,5, 70,5 và 69,0.

| Phần việc | Notebook Kaggle | Mã trong repo |
|---|---|---|
| Phân tích search với PRM: khoảng tin cậy, so sánh cách gộp điểm, chọn phương pháp theo độ khó (CPU) | [ttc-analysis-cpu](https://www.kaggle.com/code/minucelowcode/ttc-analysis-cpu) | `scripts/ttc-analysis.py` |
| Vẽ hình (CPU) | [ttc-plot-figures-cpu](https://www.kaggle.com/code/minucelowcode/ttc-plot-figures-cpu) | `notebooks/plot-test-time-compute.ipynb` |
| Sinh thêm 128 mẫu độc lập mỗi câu để chia độ khó (GPU) | [ttc-indep-bins-gpu](https://www.kaggle.com/code/minucelowcode/ttc-indep-bins-gpu) | chỉ có trên Kaggle |
| Chia độ khó bằng 128 mẫu độc lập (CPU) | [ttc-indep-analysis-cpu](https://www.kaggle.com/code/minucelowcode/ttc-indep-analysis-cpu) | `scripts/ttc-indep-analysis.py` |
| So sánh với model lớn: chạy greedy các model 1,5B, 3B, 7B (GPU) | [ttc-sec7-pretrain-vs-test-time](https://www.kaggle.com/code/minucelowcode/ttc-sec7-pretrain-vs-test-time) | `notebooks/pretrain-vs-test-time.ipynb` |
| So sánh với model lớn: khoảng tin cậy (CPU) | [ttc-sec7-ci-cpu](https://www.kaggle.com/code/minucelowcode/ttc-sec7-ci-cpu) | `scripts/ttc-sec7-ci.py` |
| Lookahead k=3 và chạy lại beam (GPU) | [ttc-lookahead-gpu](https://www.kaggle.com/code/minucelowcode/ttc-lookahead-gpu) | `notebooks/ttc-lookahead.ipynb` |
| Lookahead: khoảng tin cậy (CPU) | [ttc-lookahead-ci-cpu](https://www.kaggle.com/code/minucelowcode/ttc-lookahead-ci-cpu) | `scripts/ttc-lookahead-ci.py` |

### Nguyễn Chế Định ([@Chinh-de](https://github.com/Chinh-de)): chạy đủ 500 câu, phân tích, cải tiến beam tăng cấp và demo web

- Pipeline chạy lại được: `src/ttc/` (chấm đáp án, gọi model, search, phân tích, lưu kết quả), `configs/`, `tests/` (chạy không cần GPU), `scripts/run_gpu.py`, `scripts/analyze.py`.
- Chạy đủ 500 câu trên Kaggle (bảng dưới): 64 lời giải mỗi câu và điểm PRM, beam N=4, 16, 64, greedy 4 model, lookahead k=3.
- Phân tích 500 câu, tách 200 câu đã dùng khi thiết kế và 300 câu mới để kiểm chứng: `scripts/analyze_full500.py`, `scripts/analyze_lookahead.py` (gộp nhiều phiên chạy theo chỉ số câu), `scripts/analyze_extras.py` (độ khó chia bằng mẫu độc lập, hiệu chỉnh PRM); kết quả trong `results/full500/`.
- Dữ liệu thô 500 câu và mô tả từng file: [results/full500/data/README.md](results/full500/data/README.md); `notebooks/reproduce-500.ipynb` chạy lại toàn bộ phân tích trên CPU.
- Cải tiến ngoài phần tái lập: beam tăng cấp. Xem [notebooks/cascade-beam.ipynb](notebooks/cascade-beam.ipynb) (cài đặt, bảng và hình so sánh, chỉ cần CPU) và mục [Cải tiến](#cải-tiến) bên dưới.
- Demo web: `web/`, `scripts/export_web_data.py`.
- Chạy trên Kaggle (tài khoản `chinhde`, `bodoict`). Mỗi mục dưới đây chia thành nhiều phiên chạy song song hoặc nối tiếp cho cùng một phần việc:

| Phần việc | Notebook Kaggle |
|---|---|
| Chạy thử pipeline trên vài câu, đo tốc độ chấm PRM để chọn cấu hình | [ttc-smoke](https://www.kaggle.com/code/chinhde/ttc-smoke), [pipeline-smoke](https://www.kaggle.com/code/bodoict/pipeline-smoke), [ttc-prm-speed](https://www.kaggle.com/code/chinhde/ttc-prm-speed) |
| Sinh 64 lời giải mỗi câu và chấm PRM | [ttc-full500-samples](https://www.kaggle.com/code/chinhde/ttc-full500-samples) |
| Beam search N=4, 16, 64 (chia nhiều phiên cho các câu cuối và các câu còn thiếu) | [ttc-full500-beam](https://www.kaggle.com/code/chinhde/ttc-full500-beam), [ttc-full500-beam-rev](https://www.kaggle.com/code/chinhde/ttc-full500-beam-rev), [ttc-full500-beam-gap](https://www.kaggle.com/code/chinhde/ttc-full500-beam-gap) |
| Greedy của model 0,5B, 1,5B, 3B, 7B (Mục 7) | [ttc-full500-greedy](https://www.kaggle.com/code/chinhde/ttc-full500-greedy) |
| Lookahead k=3, N=4 và N=16 (N=16 chia song song, 80 câu cuối chạy riêng) | [ttc-lookahead500-n4](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n4), [ttc-lookahead500-n16](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16), [ttc-lookahead500-n16-tail](https://www.kaggle.com/code/bodoict/ttc-lookahead500-n16-tail) |

Bản tải về trong `notebooks/`: `pipeline-smoke.ipynb`, `full500-samples.ipynb`, `full500-beam.ipynb`, `full500-greedy.ipynb`; `reproduce-500.ipynb` chạy lại phân tích 500 câu.

#### Cải tiến

Dựa trên việc PRM hiệu chỉnh tốt (ECE 0,027 trên 32.000 lời giải), nên điểm PRM dùng được làm tín hiệu để quyết định có tính thêm hay không.
Khoảng tin cậy 95% bootstrap ghép cặp; "kiểm chứng chéo" là chọn tham số trên một nửa 500 câu, đo trên nửa còn lại rồi đổi vai.

| Cải tiến | Cách làm | Kết quả | Notebook và mã |
|---|---|---|---|
| Beam tăng cấp | Chạy beam N=4; nếu điểm PRM cao nhất chưa đạt ngưỡng thì lên N=16, rồi N=64. Lời giải của mọi bậc gộp lại, bỏ phiếu theo bình phương điểm PRM | So với beam N=64: +3,3 [+1,5; +5,3] với trung bình khoảng 41 lời giải (500 câu, kiểm chứng chéo); +3,0 [+0,0; +6,0] trên 300 câu mới (ngưỡng 0,8) | [notebooks/cascade-beam.ipynb](notebooks/cascade-beam.ipynb): giải thích, cài đặt, ví dụ từng câu, bảng kết quả trên 300 câu mới và 500 câu, hình so sánh với majority, Best-of-N, beam cố định (chạy dưới 1 phút trên CPU). Mã dùng cho báo cáo: `src/ttc/cascade.py`, `scripts/analyze_full500.py` |

Giới hạn: trên 300 câu mới, beam tăng cấp chỉ vừa chạm ngưỡng ý nghĩa.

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
- Lookahead gộp nhiều file theo chỉ số câu: `python scripts/analyze_lookahead.py 16 <file1> <file2>` (xem docstring trong script).

Khoảng 30 biến thể đã thử trên 200 câu đầu, nên số 500 câu hơi lạc quan; 300 câu còn lại là kiểm tra sạch hơn.
Dữ liệu thô nằm trong `results/full500/data/`; nguồn tải, cấu trúc từng file xem [results/full500/data/README.md](results/full500/data/README.md). Notebook `notebooks/reproduce-500.ipynb` chạy lại toàn bộ phân tích.

## Demo web

```bash
python scripts/export_web_data.py   # tạo dữ liệu từng câu (khoảng 20 giây)
cd web
npm install
npm run dev                         # hoặc npm run build rồi mở dist/
```

Bốn tab: tổng quan kết quả, lịch sử các lần chạy (cấu hình, số liệu, log), nhật ký từng câu trong đủ 500 câu (mỗi chiến thuật
chọn đáp án ra sao) và so sánh hai chiến thuật theo từng câu. Chi tiết ở [web/README.md](web/README.md).

## Nguồn

- Snell, Lee, Xu, Kumar (2024), arXiv:2408.03314.
- Ba hàm chuẩn bị đầu vào PRM trong `src/ttc/models.py` lấy từ
  [SkyworkAI/skywork-o1-prm-inference](https://github.com/SkyworkAI/skywork-o1-prm-inference).
