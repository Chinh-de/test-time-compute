import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, CartesianGrid, ResponsiveContainer } from "recharts";
import { useJson } from "../lib.js";

const METHODS = [
  ["majority", "Bỏ phiếu đa số", "#8a94a6"],
  ["best-of-n", "PRM Best-of-N", "#2a78d6"],
  ["beam", "Beam search", "#e07b1f"],
];

export default function Curves() {
  const { data, error } = useJson("tables.json");
  if (error) return <p className="error">Không nạp được dữ liệu: {String(error)}</p>;
  if (!data) return <p className="muted">Đang nạp dữ liệu...</p>;

  const ns = [...new Set(data.accuracy.map((r) => r.N))].sort((a, b) => a - b);
  const curve = ns.map((n) => {
    const row = { N: n };
    METHODS.forEach(([m]) => {
      const hit = data.accuracy.find((r) => r.method === m && r.N === n);
      if (hit) row[m] = hit.all_500;
    });
    return row;
  });
  const at = (m, n) => data.accuracy.find((r) => r.method === m && r.N === n).all_500;
  const big = data.pretrain_vs_testtime.find((r) => r.model === "7B" && r.R === 0.79);
  const mid = data.pretrain_vs_testtime.find((r) => r.model === "1.5B" && r.R === 0.16);

  return (
    <div className="block">
      <h2><span className="num">2</span> Nghĩ nhiều hơn thì đúng nhiều hơn</h2>
      <p className="lead">Độ chính xác trên đủ 500 câu khi tăng số lời giải N. Model chỉ có 0,5 tỉ tham số, mới đạt 27% nếu trả lời một lần.</p>

      <div className="card">
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={curve} margin={{ top: 8, right: 20, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="#eceff3" vertical={false} />
            <XAxis dataKey="N" scale="log" type="number" domain={[1, 64]} ticks={ns} tick={{ fontSize: 14 }} />
            <YAxis domain={[20, 70]} ticks={[20, 30, 40, 50, 60, 70]} unit="%" tick={{ fontSize: 14 }} />
            <Tooltip formatter={(v) => `${v}%`} labelFormatter={(l) => `N = ${l}`} />
            <Legend />
            {METHODS.map(([m, label, color]) => (
              <Line key={m} dataKey={m} name={label} stroke={color} strokeWidth={3} dot={{ r: 5 }} connectNulls isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="facts">
        <div className="fact"><span className="big">{at("majority", 64)}%</span><span>đa số, N=64</span></div>
        <div className="fact"><span className="big">{at("best-of-n", 64)}%</span><span>PRM Best-of-N, N=64</span></div>
        <div className="fact hl"><span className="big">{at("beam", 64)}%</span><span>beam search, N=64</span></div>
      </div>

      <div className="card note-good">
        <b>Khớp paper:</b> thứ tự beam &gt; Best-of-N &gt; đa số. Cho PRM chấm từng bước giúp tìm được nhiều lời giải đúng hơn.
      </div>
      <div className="card note-bad">
        <b>Không khớp paper:</b> paper cho là model nhỏ có thể thắng model lớn gấp 14 lần. Ở đây, 0,5B thua Qwen2.5-7B {Math.abs(big.diff)} điểm
        ({big.test_time}% so với {big.greedy}%). Chỉ thắng được Qwen2.5-1.5B khi suy luận ít ({mid.test_time}% so với {mid.greedy}%, +{mid.diff} điểm).
      </div>
    </div>
  );
}
