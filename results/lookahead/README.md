# Lookahead search và độ nhiễu của beam (Snell et al. 2024, §5.2)

Qwen2.5-0.5B + PRM Skywork, 200 câu MATH-500. Notebook sinh kết quả: [../../notebooks/ttc-lookahead.ipynb](../../notebooks/ttc-lookahead.ipynb) (Kaggle 2× T4, khoảng 7,3 giờ cho 4 giai đoạn). Phân tích CI: [../../scripts/ttc-lookahead-ci.py](../../scripts/ttc-lookahead-ci.py) (CPU, khoảng 1,5 phút). Số liệu: [lookahead_ci.json](lookahead_ci.json). Hình: [fig_lookahead.png](fig_lookahead.png).

**Lookahead k=3** (cài đặt của nhóm, theo mô tả §5.2): với mỗi ứng viên còn sống, rollout tham lam (nhiệt độ 0) thêm 3 bước, chấm PRM ở cuối rollout, dùng điểm đó để chọn N/M ứng viên giữ lại. Đáp án cuối vẫn là Best-of-N weighted trên các lời giải đã kết thúc. Chi phí tính theo bài gốc: `N × (k+1)` lời giải (N=4 → 16, N=16 → 64).

## Độ chính xác

| Cấu hình | Chi phí | Accuracy |
|---|---|---|
| Beam (N=4, M=2), 1 lần | 4 | 56,0 |
| Lookahead k=3 (N=4, M=2) | 16 | 59,5 |
| Beam (N=16, M=4), 3 lần chạy | 16 | 71,5 / 70,5 / 69,0 (TB 70,3) |
| Lookahead k=3 (N=16, M=4) | 64 | 69,0 |
| BoN weighted | 16 / 64 | 61,7 / 65,5 |
| Beam (N=64, M=4) / (N=64, M=8) | 64 | 72,0 / 76,5 |

## So sánh cặp (điểm %, CI 95% bootstrap theo câu hỏi)

| So sánh | Chênh lệch | |
|---|---|---|
| Lookahead − Beam, cùng N=4 (chi phí gấp 4) | +3,5 [−2,0; +9,0] | chưa có ý nghĩa |
| Lookahead − Beam, cùng N=16 (TB 3 lần chạy) | −1,3 [−5,2; +2,5] | chưa có ý nghĩa |
| Lookahead (chi phí 16) − Beam N=16 | **−10,8** [−16,0; −5,5] | beam thắng |
| Lookahead (chi phí 16) − BoN@16 | −2,2 [−6,8; +2,5] | chưa có ý nghĩa |
| Lookahead (chi phí 64) − BoN@64 | +3,5 [−0,5; +8,0] | chưa có ý nghĩa |
| Lookahead (chi phí 64) − Beam N=64, M=4 | −3,0 [−8,0; +2,0] | chưa có ý nghĩa |
| Lookahead (chi phí 64) − Beam N=64, M=8 | **−7,5** [−12,5; −2,5] | beam thắng |

## Nhiễu giữa các lần chạy beam

Ba lần chạy beam (N=16, M=4) cho 71,5 / 70,5 / 69,0. Hai lần chạy bất kỳ khác kết quả ở 7,5–11,0% số câu. Con số 71,5 ở kết quả Mục 5 là lần cao nhất trong ba lần. Chênh lệch cặp giữa hai lần chạy là −1,0 và −2,5 so với lần 1 (đều chưa có ý nghĩa). Vì vậy khoảng chênh vài điểm giữa các cấu hình beam khác nhau (một lần chạy) không nên diễn giải mạnh; chênh lớn như Beam − BoN ở N=16 (+9,8 với lần 1, khoảng +8,6 với trung bình ba lần) vẫn đủ lớn.

## Đối chiếu với bài gốc

| Nhận định của Snell (§5.3, Hình 3) | Kết quả |
|---|---|
| Lookahead nhìn chung kém hơn khi tính cùng chi phí sinh | **Tái lập một phần.** Ở cùng chi phí, lookahead thua beam (−10,8 và −7,5, CI không chứa 0) và không hơn BoN có ý nghĩa. Ở cùng N, không có khác biệt có ý nghĩa. |
| Lookahead (tối ưu mạnh hơn) bị khai thác PRM nhiều hơn | Không kiểm tra trực tiếp. Chỉ thấy: ở bin 5, lookahead N=16 đạt 5% so với 14% của beam (−9,2 [−18,3; −1,7]), bin khác không có khác biệt có ý nghĩa. |

## Hạn chế

- Chỉ k=3 và hai cấu hình (N=4, M=2), (N=16, M=4). Bài gốc còn k=1, N đến 256 và hai cách chọn M.
- Lookahead một lần chạy, nhiễu của nó chưa đo (beam cho thấy khoảng 1–2 điểm).
- Cài đặt do nhóm tự viết và chưa đối chiếu với mã của tác giả. Phần chọn đáp án cuối và cách gộp ứng viên kết thúc dùng lại mã beam của notebook Mục 5.
- Chi phí đếm theo công thức `N × (k+1)` của bài gốc; không đo thời gian chạy (theo log Kaggle, lookahead N=16 chạy khoảng 3,4 giờ so với khoảng 1,2 giờ của beam N=16, tức gấp khoảng 3 lần; chỉ mang tính tham khảo vì chưa đo kỹ).
- Bin theo độ khó dùng pass@1 trên 64 mẫu chung (xem `results/section5/README.md`).
