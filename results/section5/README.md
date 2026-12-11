# Kết quả Mục 5 (Snell et al. 2024): search với PRM

Qwen2.5-0.5B-Instruct (policy) + Skywork-o1-Open-PRM-Qwen-2.5-1.5B, 200 câu MATH-500 (40 câu mỗi level), 64 mẫu mỗi câu.
Chấm bằng `math-verify`. Khoảng tin cậy (CI) 95% tính bằng bootstrap theo câu hỏi (2000 lần). So sánh hai phương pháp dùng **bootstrap cặp** trên hiệu từng câu, nên chặt hơn so với nhìn hai CI riêng lẻ chồng nhau.

Pass@1 trung bình: **33,1%**.

## Accuracy theo ngân sách N (%, CI 95%)

| N | Majority | PRM Best-of-N (weighted) | Beam M=4 | Beam M=√N |
|---|---|---|---|---|
| 1 | 33,1 [28,5; 37,9] | 33,1 [28,5; 37,9] | – | – |
| 2 | 34,2 [29,8; 38,9] | 42,8 [37,7; 48,0] | – | – |
| 4 | 40,7 [35,4; 46,2] | 51,1 [45,6; 56,7] | 54,5 [48,0; 61,5] | 56,0 [49,0; 63,0] |
| 8 | 46,4 [40,4; 52,4] | 57,4 [51,4; 63,2] | – | – |
| 16 | 50,8 [44,6; 57,0] | 61,7 [55,3; 67,9] | 71,5 [65,0; 77,5] | 71,5 [65,0; 77,5] |
| 32 | 52,3 [45,8; 59,0] | 64,6 [58,2; 70,7] | – | – |
| 64 | 54,5 [47,5; 61,5] | 65,5 [58,5; 72,0] | 72,0 [66,0; 78,0] | 76,5 [70,0; 82,0] |

Beam M=√N: (N=4, M=2), (N=16, M=4), (N=64, M=8). Hình: [fig3_ci.png](fig3_ci.png).

## Chênh lệch cặp (điểm phần trăm, CI 95%)

| So sánh | N | Chênh lệch | Có ý nghĩa? |
|---|---|---|---|
| BoN weighted − Majority | 2 / 4 / 8 / 16 / 32 / 64 | +8,7 / +10,4 / +11,0 / +10,9 / +12,2 / +11,0 | Có, mọi N |
| Beam M=4 − BoN | 4 | +3,4 [−1,2; +8,1] | **Không** |
| Beam M=√N − BoN | 4 | +4,9 [+0,5; +9,0] | Có (sát ngưỡng) |
| Beam − BoN | 16 | +9,8 [+5,1; +14,6] | Có |
| Beam M=4 − BoN | 64 | +6,5 [+2,0; +11,5] | Có |
| Beam M=√N (8) − BoN | 64 | +11,0 [+5,5; +16,0] | Có |
| Beam M=8 − Beam M=4 | 64 | +4,5 [+0,5; +8,5] | Có (sát ngưỡng) |
| BoN `last` − `min` | 64 | +1,5 [−1,0; +4,0] | **Không** |
| BoN `last` − `prod` | 64 | +1,5 [−2,5; +5,5] | **Không** |

AUROC của PRM (đúng/sai của lời giải): `last` 0,956, `min` 0,956, `prod` 0,925.
Cách tổng hợp điểm theo đáp án (weighted) cho kết quả tốt hơn chọn lời giải có điểm cao nhất (naive), xem [fig_ablation.png](fig_ablation.png). Naive-`last` gần như đứng yên từ N=32 đến N=64 (khoảng 60,5%, đọc từ hình, chưa có trong bảng số).

## Theo độ khó (bin 1 = dễ, bin 5 = khó, 40 câu mỗi bin; bin chia theo pass@1 trên 64 mẫu)

| N | Phương pháp | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 16 | BoN weighted | 100 | 100 | 77 | 31 | 1 |
| 16 | Beam (M=4) | 100 | 95 | 90 | 57 | 15 |
| 64 | BoN weighted | 100 | 100 | 82 | 45 | 0 |
| 64 | Beam M=4 | 100 | 98 | 90 | 52 | 20 |
| 64 | Beam M=8 | 100 | 100 | 90 | 65 | 28 |

Hình: [fig3_right_bins.png](fig3_right_bins.png). Mỗi bin chỉ có 40 câu nên CI rất rộng (xem hình).

## Compute-optimal (Hình 4)

| N | BoN weighted | CO (oracle) | CO (dự đoán) | CO (oracle, bin từ 32 mẫu độc lập) |
|---|---|---|---|---|
| 4 | 51,1 | 55,1 | 53,0 | 53,3 |
| 16 | 61,7 | 71,8 | 71,1 | 71,9 |
| 64 | 65,5 | 74,4 | 74,1 | 74,9 |

Compute-optimal ở N=16 (71,8%) vượt BoN ở N=64 (65,5%), tức ít compute hơn 4 lần. Chọn phương pháp bằng kiểm định chéo 2 phần trong mỗi bin. Ở N=64 compute-optimal (74,4%) thấp hơn beam M=8 cố định (76,5%) vì chọn trên chỉ 20 câu mỗi phần nên nhiễu. Hình: [fig4_compute_optimal.png](fig4_compute_optimal.png).
Kiểm tra rò rỉ: bin tính từ 32 mẫu độc lập trùng 85% với bin từ 64 mẫu, và kết quả compute-optimal gần như không đổi (cột cuối).

### Bin từ 128 mẫu độc lập (đúng cách làm của bài gốc, §3.2)

Sinh thêm 128 mẫu mỗi câu (seed khác), chấm PRM, dùng để chia bin. Đánh giá vẫn trên 64 mẫu và các file beam cũ. Hình: [fig4_indep_bins.png](fig4_indep_bins.png), số liệu: [curves_indep.json](curves_indep.json), script: [../../scripts/ttc-indep-analysis.py](../../scripts/ttc-indep-analysis.py).

| N | BoN weighted | CO (bin 64 mẫu chung) | CO (bin 128 độc lập, oracle) | CO (bin 128 độc lập, dự đoán) |
|---|---|---|---|---|
| 4 | 51,1 | 55,1 | 56,2 | 54,2 |
| 16 | 61,7 | 71,8 | 71,9 | 70,7 |
| 64 | 65,5 | 74,4 | 75,1 | 73,5 |

- CO − BoN (oracle, bin độc lập), CI 95% bootstrap: N=4: +6,1 [0,2; 12,1]; N=16: +10,3 [5,5; 14,9]; N=64: +10,5 [5,2; 16,5].
- Bin mới trùng bin cũ 82%. Tương quan pass@1 giữa hai bộ mẫu 0,988. Tương quan pass@1 với điểm PRM trung bình 0,956. Bin dự đoán kém bin oracle khoảng 1–2 điểm.
- Kết luận compute-optimal ít compute hơn 4 lần (N=16 so với BoN ở N=64) không đổi. Ở N=4 khoảng tin cậy sát 0, nên chỉ là xu hướng.
- `math-verify` báo 2 lần "Timeout during comparison" khi chấm. Chưa đếm số đáp án bị ảnh hưởng; pass@1 (0,335 so với 0,331) cho thấy ảnh hưởng nhỏ.

## Đối chiếu với bài gốc

| Nhận định của Snell | Kết quả |
|---|---|
| PRM Best-of-N tốt hơn majority, khoảng cách tăng theo N | Tái lập. Hơn 8,7–12,2 điểm ở mọi N ≥ 2. Khoảng cách không tăng đều sau N=4. |
| Beam tốt hơn BoN khi ngân sách nhỏ | Tái lập ở N=16. Ở N=4 chỉ có ý nghĩa với M=√N. |
| Lợi thế của beam giảm khi N lớn | **Chỉ một phần.** Beam M=4 chững lại (71,5 → 72,0), nhưng M=√N vẫn tăng (76,5). |
| Câu dễ hợp BoN, câu trung bình hợp beam | Một phần. Bin 1–2 đều gần 100%. Beam hơn rõ ở bin 3–5, kể cả bin khó nhất (28% so với 0%). |
| Compute-optimal đạt BoN với ít compute hơn | Tái lập: ít hơn 4 lần. Bản dự đoán gần với oracle. |

## Hạn chế

- 200 câu, 40 câu mỗi bin: CI rộng, chênh vài điểm thường chưa có ý nghĩa.
- PRM Skywork có sẵn, không train riêng cho policy như bài gốc.
- Bin độ khó dùng 128 mẫu độc lập (bài gốc dùng 2048 mẫu). Bảng cũ ở trên dùng 64 mẫu chung với BoN; kết luận compute-optimal không đổi khi chuyển sang bin độc lập.
- N tối đa 64 (bài gốc 256), chưa chạy lookahead search.
- File beam chỉ lưu lời giải cuối, không lưu tổng token sinh ra, nên không vẽ được trục compute theo token.
- **Chưa có kết quả Mục 7** (so với model lớn hơn chạy greedy).

## Tái tạo

1. Tải thư mục `ttc-results/*.pkl` lên Kaggle thành dataset.
2. Tạo notebook (CPU, Internet ON), thêm dataset đó làm input, chạy [../../scripts/ttc-analysis.py](../../scripts/ttc-analysis.py). Mất khoảng 1 phút.
3. Output: các hình, `accuracy_table.csv`, `curves.json` (cùng nội dung với thư mục này) và `problems_demo.json` (24 câu cùng 64 lời giải và điểm PRM từng bước, dùng cho demo).
