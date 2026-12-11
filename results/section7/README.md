# Kết quả Mục 7 (Snell et al. 2024): đổi pretraining compute lấy test-time compute

So sánh **Qwen2.5-0.5B + compute-optimal search với PRM** (kết quả Mục 5) với **model lớn hơn chạy greedy**, cùng FLOPs.
200 câu MATH-500. Greedy chạy trên Kaggle (2× T4, vLLM 0.11, fp16), mất khoảng 17 phút cho cả 4 model (7B: 133 giây).

Quy đổi: model lớn M lần chạy greedy tốn bằng model nhỏ sinh `N_eq = M + 3(M−1)/R` lời giải, `R = D_inference / D_pretrain`.
Test-time dùng ngân sách N lớn nhất trong {1, 2, 4, 8, 16, 32, 64} không vượt `N_eq`. FLOPs của PRM không được tính (giống bài gốc, có lợi cho test-time).
Chênh lệch = (0,5B + test-time) − (model lớn greedy), điểm phần trăm. CI 95% bootstrap **cặp theo câu hỏi** (4000 lần).

## Toàn bộ 200 câu

| Model lớn | M | R | N_eq | N dùng | Test-time | Greedy | Chênh lệch [CI 95%] |
|---|---|---|---|---|---|---|---|
| 1,5B | 3,1 | 22 | 3,4 | 2 | 42,7 | 59,0 | **−16,3** [−21,3; −11,4] |
| 1,5B | 3,1 | 0,79 | 11,2 | 8 | 55,8 | 59,0 | −3,2 [−7,8; +1,3] |
| 1,5B | 3,1 | 0,16 | 42,8 | 32 | 70,8 | 59,0 | **+11,8** [+6,3; +17,4] |
| 3B | 6,2 | 22 | 7,0 | 4 | 54,7 | 69,0 | **−14,3** [−19,5; −8,9] |
| 3B | 6,2 | 0,79 | 26,2 | 16 | 71,2 | 69,0 | +2,2 [−2,6; +7,0] |
| 3B | 6,2 | 0,16 | 104,8 | 64 (cắt) | 72,1 | 69,0 | +3,1 [−1,3; +7,6] |
| 7B | 15,4 | 22 | 17,4 | 16 | 71,2 | 81,5 | **−10,3** [−15,6; −5,3] |
| 7B | 15,4 | 0,79 | 70,2 | 64 (cắt) | 72,1 | 81,5 | **−9,4** [−14,4; −4,5] |
| 7B | 15,4 | 0,16 | 285,9 | 64 (cắt) | 72,1 | 81,5 | **−9,4** [−14,4; −4,5] |

In đậm: khoảng tin cậy không chứa 0. "Cắt": `N_eq > 64` nhưng chỉ có kết quả đến N=64, nên test-time bị **đánh giá thấp** ở các dòng này. Hình: [fig9_ci.png](fig9_ci.png), [fig9_pretrain_vs_testtime.png](fig9_pretrain_vs_testtime.png).
Trong CSV/JSON gốc `N_eq` của 3B ở R=0,16 là 104,6 (đọc số tham số từ Hugging Face); script CI dùng số tham số ước lượng nên ra 104,8. N dùng không đổi.

## Theo bin độ khó

Chỉ 18/45 ô (3 model × 3 R × 5 bin) có CI không chứa 0. Mỗi bin 40 câu nên CI rộng. Các ô đáng chú ý (test-time − greedy):

- **Test-time thắng:** 1,5B, R=0,16, bin 4: +26,3 [+9,0; +43,6]. 3B, R=0,16, bin 4: +17,0 [+4,4; +30,8].
- **Greedy thắng ở bin dễ và trung bình khi R lớn:** 1,5B, R=22, bin 1–4 (−3,4 đến −38,9). 7B, R=0,79 và 0,16, bin 2–4 (−5,9 đến −15,5).
- Chi tiết đầy đủ: [sec7_ci_table.csv](sec7_ci_table.csv).

## Đối chiếu với bài gốc

| Nhận định của Snell (§7, Hình 9) | Kết quả |
|---|---|
| Model ~14× lớn hơn, test-time thắng ở câu dễ và trung bình hoặc khi R≪1 | **Không tái lập** với 7B (15,4×): greedy hơn 9–10 điểm ở mọi R; test-time chỉ không thua ở bin 1. |
| R≫1: pretraining thắng | Tái lập: ở R=22 greedy thắng với cả 3 model (CI không chứa 0). |
| R≪1: test-time có lợi hơn | **Một phần:** thắng với 1,5B (+11,8, có ý nghĩa), +3,1 với 3B (chưa có ý nghĩa), thua với 7B. |
| Test-time thắng ở câu dễ/trung bình, pretraining thắng ở câu khó | Không rõ: lợi thế test-time (khi có) tập trung ở **bin 4**, không phải bin dễ. Bin 1 gần 100% ở mọi cách nên không phân biệt được. |

Xu hướng chung: model lớn hơn thì ngưỡng R để test-time có lợi càng nhỏ, và với 7B thì không đạt ngưỡng trong phạm vi N ≤ 64.

### Giải thích có thể (chưa kiểm chứng)

1. Qwen2.5-Instruct được post-training rất mạnh cho toán. Khoảng cách pass@1 giữa 0,5B (33,1%) và 7B (81,5%) lớn hơn nhiều so với thiết lập bài gốc, nên test-time khó bù.
2. Bài gốc dùng cùng một model nền với dữ liệu pretraining như nhau. Ở đây các cỡ Qwen khác nhau cả về post-training, nên "cùng dữ liệu" chỉ gần đúng.
3. Đường test-time bị cắt ở N=64 (bài gốc tới 256), bất lợi cho test-time ở R nhỏ. Chưa chạy N=256 nên không biết cắt này làm lệch bao nhiêu.

## Hạn chế

- 200 câu, 40 câu mỗi bin. CI chỉ phản ánh nhiễu do chọn câu hỏi; không phản ánh nhiễu do chọn chiến lược compute-optimal (cố định trong lúc bootstrap) hay do lấy mẫu của policy.
- Greedy chỉ chạy một lần, quy ước giải mã khác nhau giữa các cỡ model (cùng prompt, `max_tokens=1024`) có thể ảnh hưởng.
- Không tính FLOPs của PRM, có lợi cho test-time. Không điều chỉnh theo số token (`token_adjust=False`, bài gốc cũng giả định bằng nhau).
- Bin độ khó dùng pass@1 của 0,5B trên 64 mẫu chung (xem `results/section5/README.md` về kiểm tra bin độc lập).

## Tái tạo

1. Greedy: chạy [../../notebooks/pretrain-vs-test-time.ipynb](../../notebooks/pretrain-vs-test-time.ipynb) trên Kaggle (2× T4, Internet ON). **Lưu ý:** notebook này không có bước cài `vllm`; trên môi trường Kaggle mới cần thêm `!pip install -q "vllm==0.11.0" "transformers>=4.56,<5"` ở cell đầu (lần chạy này đã làm vậy; bản trong repo chưa sửa).
2. CI: tạo dataset từ `ttc-results/*.pkl` và các file `greedy_*.pkl`, rồi chạy [../../scripts/ttc-sec7-ci.py](../../scripts/ttc-sec7-ci.py) trên Kaggle CPU (khoảng 1 phút).
