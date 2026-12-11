# Chia ngân sách test-time thích ứng theo từng câu hỏi

Phần mở rộng so với Snell et al. (2024). Notebook sinh toàn bộ số liệu: [../../notebooks/adaptive-allocation.ipynb](../../notebooks/adaptive-allocation.ipynb)
(Kaggle CPU, vài phút, không gọi model). Mã có test: [../../src/ttc/](../../src/ttc/).

## Câu hỏi

Snell et al. chọn chiến lược theo độ khó nhưng không tính chi phí ước lượng độ khó. Nếu quyết định **ngay trong lúc giải** thì có hơn chia đều không?

## Thiết lập

200 câu MATH-500, 64 lời giải mỗi câu (Qwen2.5-0.5B-Instruct), PRM Skywork 1.5B, đáp án chọn theo PRM weighted.
Đây là **phát lại** lời giải đã sinh theo 200 thứ tự ngẫu nhiên, không phải chạy model theo kiểu thích ứng.

| Phương pháp | Cách cấp lời giải |
|---|---|
| Chia đều | mọi câu N lời giải |
| Dừng theo ngưỡng | theo ý tưởng Zuo & Zhu (2025, arXiv:2506.12721): dừng khi điểm PRM cao nhất (hoặc mức đồng thuận) đạt ngưỡng |
| Lợi dự đoán | hồi quy ridge đoán mức tăng P(đúng) khi sinh thêm 16 lời giải, cấp đợt 4 lời giải cho câu lợi nhất |

Ngưỡng và mô hình học trên một nửa số câu, đánh giá trên nửa kia. So ở **cùng số token** (không tính token của PRM). CI 95% bootstrap cặp theo câu hỏi.

## Kết quả (điểm % hơn chia đều cùng token)

| Ngân sách | Dừng theo PRM | Lợi dự đoán |
|---|---|---|
| 8 | +1,4 [+0,8; +1,9] | +2,8 [+1,6; +4,1] |
| 12 | +1,1 [+0,3; +1,8] | +2,5 [+1,2; +4,0] |
| 16 | +1,1 [+0,5; +1,7] | +2,4 [+1,0; +3,9] |
| 24 | +1,4 [−0,1; +2,9] | +1,9 [+0,5; +3,4] |
| 32 | +0,8 [−0,5; +2,0] | +1,6 [+0,3; +3,1] |

Bảng đầy đủ: [adaptive_table.csv](adaptive_table.csv), [gain_table.csv](gain_table.csv). So **trực tiếp** lợi dự đoán với dừng theo PRM chỉ hơn 0,5–1,0 điểm và khoảng tin cậy phần lớn còn chạm 0.

Vì sao đổi phương pháp: dừng theo ngưỡng cấp cho nhóm khó nhất khoảng 28 lời giải (ngân sách 16) mà gần như không lợi gì ([fig_by_difficulty.png](fig_by_difficulty.png)).

## Độ vững ([robustness_table.csv](robustness_table.csv), [splits_table.csv](splits_table.csv))

- **PRM là tín hiệu chính:** bỏ điểm PRM, lợi ở N=16 giảm từ +2,4 còn +0,4. Bỏ phiếu đáp án gần như không đổi.
- **Không phụ thuộc cách chia:** 10 cách chia nửa đều dương (N=8: 1,9 đến 3,1; N=16: 2,1 đến 2,9; N=32: 1,3 đến 1,7).
- **Học chéo theo level:** vẫn dương (+2,1 / +1,7 / +1,1), ở N=32 khoảng tin cậy chạm 0.
- **Tầm nhìn:** 1–2 đợt cho kết quả nhỉnh hơn mặc định 4. Giữ 4 vì đã chọn trước, không đổi theo kết quả.
- **Thêm điểm PRM từng bước:** tốt hơn ở N=8, kém hơn ở N=32, nên không đưa vào phương pháp chính.
- **Còn chỗ cải thiện:** mốc biết trước đường cong đúng đạt +4,5 / +6,2 / +3,4. Phương pháp đạt khoảng 40–60% mốc này. Mốc là heuristic tham lam, không phải cận trên chặt.

## Hạn chế

- Phát lại tối đa 64 lời giải mỗi câu, không thử được ngân sách lớn hơn.
- CI không tính nhiễu của việc chọn ngưỡng và huấn luyện; nhiều cấu hình được so mà không hiệu chỉnh đa so sánh.
- Phương pháp lợi dự đoán được nghĩ ra sau khi xem kết quả dừng theo ngưỡng, trên cùng 200 câu. Cần bộ đề khác để xác nhận.
- Chỉ áp dụng cho Best-of-N, chưa cho beam search.
