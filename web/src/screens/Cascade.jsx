import { useMemo, useState } from "react";
import { useJson, runCascade, fixedLevel, bootstrapDiff, signed } from "../lib.js";

const PRESETS = [
  [0.5, "Rẻ nhất", "Gần như luôn dừng ở N=4"],
  [0.8, "Cân bằng", "Ngưỡng đã chọn trên 200 câu cũ"],
  [0.99, "Chắc chắn", "Hầu như câu nào cũng chạy tới N=64"],
];

function Bar({ label, value, max, cls }) {
  return (
    <div className="cmp-row">
      <span className="cmp-label">{label}</span>
      <span className="cmp-track"><span className={"cmp-fill " + cls} style={{ width: `${(value / max) * 100}%` }} /></span>
      <span className="cmp-value">{value.toFixed(0)}</span>
    </div>
  );
}

export default function Cascade() {
  const { data: c, error } = useJson("cascade.json");
  const [t, setT] = useState(0.8);

  const view = useMemo(() => {
    if (!c) return null;
    const ids = c.isNew.map((v, i) => [v, i]).filter(([v]) => v === 1).map(([, i]) => i);   // 300 câu mới
    const big = fixedLevel(c, ids, c.levels.length - 1);
    const now = runCascade(c, ids, t, true);
    return { big, now, ci: bootstrapDiff(now.hit, big.hit), count: ids.length };
  }, [c, t]);

  if (error) return <p className="error">Không nạp được dữ liệu: {String(error)}</p>;
  if (!c || !view) return <p className="muted">Đang nạp dữ liệu...</p>;
  const { big, now, ci, count } = view;
  const diff = (now.acc - big.acc) * 100;
  const verdict = ci[0] > 0 ? "good" : ci[1] < 0 ? "bad" : "mid";
  const saved = Math.round((1 - now.tokens / big.tokens) * 100);

  return (
    <div className="block">
      <h2><span className="num">3</span> Cải tiến: câu dễ thì dừng sớm</h2>
      <p className="lead">
        Beam N=64 tốn gấp 16 lần N=4 cho mọi câu, kể cả câu dễ. <b>Beam tăng cấp</b>: chạy N=4 trước; nếu PRM đã tin chắc thì dừng,
        chưa chắc mới chạy N=16, rồi N=64. Kéo ngưỡng tin cậy để xem.
      </p>

      <div className="presets">
        {PRESETS.map(([v, name, hint]) => (
          <button key={v} className={"preset" + (Math.abs(t - v) < 0.005 ? " on" : "")} onClick={() => setT(v)}>
            <b>{name}</b><span>{hint}</span>
          </button>
        ))}
      </div>
      <label className="slider wide">
        <span>Ngưỡng tin cậy <b>{t.toFixed(2)}</b></span>
        <input type="range" min="0.5" max="1" step="0.01" value={t} onChange={(e) => setT(+e.target.value)} />
      </label>

      <div className="compare">
        <div className="card">
          <b>Số lời giải trung bình mỗi câu</b>
          <Bar label="Beam N=64" value={big.n} max={64} cls="grey" />
          <Bar label="Tăng cấp" value={now.n} max={64} cls="blue" />
          <p className="muted small">Ít hơn {Math.round((1 - now.n / big.n) * 100)}% lời giải; ít hơn {saved}% token.</p>
        </div>
        <div className="card">
          <b>Độ chính xác (%)</b>
          <Bar label="Beam N=64" value={big.acc * 100} max={100} cls="grey" />
          <Bar label="Tăng cấp" value={now.acc * 100} max={100} cls="blue" />
          <p className={"small " + (verdict === "good" ? "good-t" : verdict === "bad" ? "bad-t" : "muted")}>
            Chênh {signed(diff)} điểm, khoảng tin cậy 95% [{signed(ci[0] * 100)}; {signed(ci[1] * 100)}]
            {verdict === "mid" ? ": chưa kết luận được hơn hay kém." : verdict === "good" ? ": hơn rõ rệt." : ": kém rõ rệt."}
          </p>
        </div>
      </div>

      <div className="card note-good">
        <b>Kết quả chốt:</b> với ngưỡng 0,8, trên {count} câu chưa từng dùng khi thiết kế, tăng cấp đúng 61,7% so với 58,7% của N=64,
        dùng ít hơn 37% lời giải. Chia ngẫu nhiên trên cả 500 câu: +3,3 điểm [1,5; 5,3].
      </div>
      <div className="card note-bad">
        <b>Lưu ý trung thực:</b> khoảng tin cậy trên 300 câu mới chạm 0, nên chỉ khẳng định được là "không kém, rẻ hơn rõ". Đã thử khoảng 30 biến thể
        rồi chọn cái tốt nhất, nên số có phần lạc quan. Ý tưởng chạy rẻ trước, tăng cấp khi chưa chắc không phải mới; phần mới là áp dụng cho beam search với PRM.
      </div>
    </div>
  );
}
