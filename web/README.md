# Demo web: test-time compute

Trang demo React (Vite), một trang cuộn dọc gồm ba bước, dành cho phần demo 5 phút. Dữ liệu là kết quả chạy thật trên đủ
500 câu MATH-500 với Qwen2.5-0.5B-Instruct và PRM Skywork-o1-Open-PRM-1.5B.

| Bước | Thao tác | Điều cần thấy |
|---|---|---|
| 1. Một câu hỏi, nhiều lời giải | Chọn câu (nên thử các câu có ★), bấm N = 1, 4, 16, 64, bấm một ô để xem điểm PRM từng bước | Mỗi ô là một lời giải (xanh đúng, đỏ sai). Bỏ phiếu đa số và PRM Best-of-N chọn ra đáp án khác nhau |
| 2. Kết quả | Chỉ xem | Đường độ chính xác theo N; phần khớp và không khớp paper |
| 3. Cải tiến | Bấm một trong ba mức hoặc kéo ngưỡng | Beam tăng cấp so với beam N=64: số lời giải, token, độ chính xác, khoảng tin cậy 95% (tính ngay trong trình duyệt, trên 300 câu chưa dùng khi thiết kế phương pháp) |

## Chạy

```bash
cd web
npm install
npm run dev        # mở http://localhost:5173
npm run build      # bản tĩnh trong web/dist
```

Cần Node 18 trở lên. Dữ liệu nằm sẵn trong `public/data/`. Tạo lại từ kết quả gốc (cần Python, sau khi chạy
`scripts/analyze_full500.py`; mất khoảng 25 phút vì chấm lại toàn bộ lời giải):

```bash
python scripts/export_web_data.py
```

## Hạn chế

- Bước 1 chỉ có 24 câu minh họa trong 500 câu (9 câu mà PRM cứu được đáp án đa số, 15 câu trải đều các mức khó), chọn có chủ đích, không đại diện cho toàn tập.
- Bước 3 tính cascade trong trình duyệt từ kết quả beam đã chạy sẵn, không chạy model.
- Số cải tiến có phần lạc quan vì đã thử nhiều biến thể; số trên 300 câu mới là phép kiểm chứng sạch hơn.
