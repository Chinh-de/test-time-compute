# Demo web: test-time compute trên MATH-500

Trang React (Vite) trình bày kết quả giai đoạn 500 câu: Qwen2.5-0.5B-Instruct sinh lời giải, PRM
Skywork-o1-Open-PRM-1.5B chấm điểm từng bước. Mọi số liệu được tính từ dữ liệu thô trong `results/full500/data`.

| Tab | Nội dung |
|---|---|
| Thí nghiệm (mặc định) | Chọn một câu, xem từng chiến thuật chạy có hoạt ảnh: majority và Best-of-N (64 lời giải gom thành cột đáp án, chiều cao theo phiếu hoặc điểm PRM), beam search và lookahead (cây dựng lại từ các bước chung của lời giải cuối, rồi bỏ phiếu), beam tăng cấp (các bậc so với ngưỡng, gộp PRM²), chọn theo độ khó (nhóm độ khó, tỉ lệ chọn chiến thuật). Bấm một lời giải để đọc từng bước kèm điểm PRM |
| Tổng quan | Số chính, độ chính xác theo ngân sách (RQ1), theo độ khó và compute-optimal (RQ2), đổi pretrain lấy test-time (RQ3), cải tiến của nhóm, đối chiếu các nhận định chính của bài báo gốc |
| Nhật ký 500 câu | Chọn bất kỳ câu nào (lọc theo mức, nhóm độ khó, chiến thuật đúng/sai). Mỗi chiến thuật có log từng bước: gom phiếu, điểm PRM, đáp án được chọn, beam theo bậc dừng ở đâu, compute-optimal chọn gì. Đọc được mọi lời giải kèm điểm PRM từng bước |

Log trong demo được **tái hiện từ dữ liệu đã lưu**, không phải console gốc của Kaggle (notebook được commit không kèm
output). Beam search chỉ lưu lời giải cuối và điểm bước cuối, nên nhật ký không có cây tìm kiếm từng vòng.

## Chạy

```bash
python scripts/export_web_data.py   # từ thư mục gốc repo; khoảng 20 giây nhờ cache chấm điểm
cd web
npm install
npm run dev                         # http://localhost:5173
npm run build                       # bản tĩnh trong web/dist
```

`export_web_data.py` ghi `summary.json`, `runs.json`, `index.json` (có trong git) và `public/data/q/<i>.json`,
chi tiết từng câu (khoảng 160 MB, không commit). Phải chạy script này trước thì tab Nhật ký mới mở được lời giải.

## Lưu ý về số liệu

- Majority và Best-of-N @64 lấy giá trị kỳ vọng qua 300 lần xáo thứ tự (giống `analyze_full500.py`). Khi hoà phiếu
  thì kết quả phụ thuộc thứ tự, nên một số câu hiện "≈x% đúng".
- Beam theo bậc trong tab Thí nghiệm và nhật ký dùng ngưỡng cố định 0,8 cho cả 500 câu (68,6%). Con số 68,3% trong báo cáo
  là kiểm định chéo.
- Compute-optimal được chọn theo nhóm độ khó, nên với từng câu chỉ hiện phương pháp mà nhóm của câu đó chọn.
