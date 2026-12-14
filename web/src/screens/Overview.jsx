import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { href, num, SERIES, signed, useJson } from "../lib.js";

const NS = [1, 2, 4, 8, 16, 32, 64];

function Ci({ d, lo, hi }) {
  return <span className="mono">{signed(d)} <span className="muted">[{signed(lo)}; {signed(hi)}]</span></span>;
}

function Tile({ label, value, note, to }) {
  return (
    <a className="tile" href={to}>
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      <span className="tile-note">{note}</span>
    </a>
  );
}

function Section({ title, lead, children, link }) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          {lead && <p className="lead">{lead}</p>}
        </div>
        {link && <a className="link-btn" href={link[0]}>{link[1]} →</a>}
      </div>
      {children}
    </section>
  );
}

function AccuracyChart({ acc, look }) {
  const at = (m, n) => acc.find((r) => r.method === m && r.N === n)?.all_500 ?? null;
  const data = NS.map((n) => ({
    N: n, maj: at("majority", n), bon: at("best-of-n", n), beam: at("beam", n),
    look: look[n] ?? null,
  }));
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height={340}>
        <LineChart data={data} margin={{ top: 10, right: 24, bottom: 18, left: 0 }}>
          <CartesianGrid stroke="#e8ebf0" vertical={false} />
          <XAxis dataKey="N" tickLine={false} axisLine={{ stroke: "#c9ced6" }}
            label={{ value: "Ngân sách (số lời giải sinh ra; lookahead tính theo chi phí N·(k+1))", position: "insideBottom", offset: -10, fontSize: 13 }} />
          <YAxis domain={[20, 70]} ticks={[20, 30, 40, 50, 60, 70]} tickLine={false} axisLine={false} unit="%" width={48} />
          <Tooltip formatter={(v, name) => [`${num(v)}%`, SERIES[name]?.label ?? name]} labelFormatter={(n) => `N = ${n}`} />
          <Legend verticalAlign="top" height={30} formatter={(k) => SERIES[k].label} />
          {["bon", "beam", "maj", "look"].map((k) => (
            <Line key={k} dataKey={k} stroke={SERIES[k].color} strokeWidth={2} connectNulls
              dot={{ r: 4, strokeWidth: 2, stroke: "#fff", fill: SERIES[k].color }} activeDot={{ r: 6 }} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function verdictClass(v) {
  if (v.startsWith("Khớp")) return "ok";
  if (v.startsWith("Một phần")) return "part";
  if (v.startsWith("Không")) return "no";
  return "na";
}

export default function Overview() {
  const { data: s, error } = useJson("summary.json");
  if (error) return <p className="error">Không nạp được summary.json: {String(error.message)}</p>;
  if (!s) return <p className="muted pad">Đang nạp dữ liệu...</p>;

  const acc = s.accuracy;
  const at = (m, n, col = "all_500") => acc.find((r) => r.method === m && r.N === n)?.[col];
  const lookRow = (t) => t?.find((r) => String(r["phương pháp"]).startsWith("Lookahead"));
  const l4 = lookRow(s.lookahead_N4), l16 = lookRow(s.lookahead_N16);
  const look = {};
  if (l4) look[l4["chi phí (lời giải)"]] = l4["độ chính xác (%)"];
  if (l16) look[l16["chi phí (lời giải)"]] = l16["độ chính xác (%)"];
  const casc = s.beam_improvements.find((r) => r.method === "cascade, pooled PRM^2" && r.questions === "all_500_crossfit");
  const greedy7 = s.pretrain_vs_testtime.find((r) => r.model === "7B")?.greedy;

  const byDiff = (n) => s.by_difficulty.filter((r) => r.N === n);
  const claimsCount = s.claims.reduce((c, r) => { const k = verdictClass(r[3]); c[k] = (c[k] || 0) + 1; return c; }, {});

  return (
    <div className="stack">
      <section className="intro">
        <h1>Model 0,5B “nghĩ lâu hơn” có giỏi hơn không?</h1>
        <p>
          Tái lập Snell và cộng sự (2024) trên đủ 500 câu MATH-500. Mọi con số trên trang được tính từ dữ liệu thô đã lưu
          (64 lời giải mỗi câu, điểm PRM từng bước, kết quả beam, lookahead, greedy). Tab <a href={href("nhat-ky")}>Nhật ký</a> cho
          xem từng câu được giải ra sao.
        </p>
      </section>

      <div className="tiles">
        <Tile label="Một lời giải (pass@1)" value={`${num(at("majority", 1))}%`} note="trung bình 64 lời giải độc lập" />
        <Tile label="Best-of-N có trọng số, N = 64" value={`${num(at("best-of-n", 64))}%`} note={`${signed(at("best-of-n", 64) - at("majority", 64))} so với majority @64`} />
        <Tile label="Beam search, N = 64" value={`${num(at("beam", 64))}%`} note={`${signed(at("beam", 64) - at("best-of-n", 64))} so với Best-of-N @64`} />
        <Tile label="Beam theo bậc (cải tiến)" value={`${num(casc.accuracy)}%`} note={`${signed(casc.diff)} so với beam @64, N TB ${num(casc.mean_N)}`} />
        <Tile label="Greedy Qwen2.5-7B (tham chiếu)" value={`${num(greedy7)}%`} note="mô hình lớn hơn 15 lần, 1 lời giải" />
      </div>

      <Section title="Độ chính xác theo ngân sách (RQ1)"
        lead="Tìm kiếm có PRM tăng độ chính xác theo lượng tính toán; beam search vượt Best-of-N ở cả ba mức đã chạy, lookahead không đáng chi phí.">
        <AccuracyChart acc={acc} look={look} />
        <table className="grid">
          <thead><tr><th>N</th>{NS.map((n) => <th key={n}>{n}</th>)}</tr></thead>
          <tbody>
            {[["majority", "maj"], ["best-of-n", "bon"], ["beam", "beam"]].map(([m, k]) => (
              <tr key={m}>
                <td><i className="sw" style={{ background: SERIES[k].color }} />{SERIES[k].label}</td>
                {NS.map((n) => <td key={n}>{at(m, n) != null ? num(at(m, n)) : "–"}</td>)}
              </tr>
            ))}
            <tr>
              <td><i className="sw" style={{ background: SERIES.look.color }} />{SERIES.look.label} (theo chi phí)</td>
              {NS.map((n) => <td key={n}>{look[n] != null ? num(look[n]) : "–"}</td>)}
            </tr>
          </tbody>
        </table>

      </Section>

      <Section title="Theo độ khó và chiến lược compute-optimal (RQ2)"
        lead="Nhóm độ khó oracle: xếp 500 câu theo tỉ lệ đúng trên 64 lời giải, chia 5 nhóm 100 câu. Compute-optimal (CO) chọn phương pháp tốt nhất cho từng nhóm trên một nửa số câu, đo trên nửa còn lại.">
        <table className="grid">
          <thead><tr><th>N</th><th>Phương pháp</th>{[1, 2, 3, 4, 5].map((b) => <th key={b}>Nhóm {b}</th>)}<th>Tất cả</th></tr></thead>
          <tbody>
            {[4, 16, 64].flatMap((n) => byDiff(n).map((r, k) => (
              <tr key={n + r.method} className={k === 0 ? "sep" : ""}>
                <td>{k === 0 ? n : ""}</td>
                <td>{r.method === "best-of-n" ? "Best-of-N" : r.method === "beam" ? "Beam" : "Compute-optimal"}</td>
                {[1, 2, 3, 4, 5].map((b) => <td key={b}>{num(r[`bin${b}`])}</td>)}
                <td><b>{num(r.all)}</b></td>
              </tr>
            )))}
          </tbody>
        </table>
        <p className="note">CO ở N = 16 đạt {num(byDiff(16).find((r) => r.method === "compute-optimal").all)}%, hơn Best-of-N @64 ({num(at("best-of-n", 64))}%) với ít hơn 4 lần
          lời giải, nhưng gần như trùng beam vì ở N ≤ 16 nhóm nào cũng chọn beam. Chỉ ở N = 64 nhóm dễ mới chuyển sang Best-of-N.</p>
      </Section>

      <Section title="Đổi pretrain lấy tính toán lúc suy luận (RQ3)"
        lead="0,5B dùng CO (độ khó oracle) với số lời giải N cho cùng tổng FLOPs, so với mô hình lớn giải greedy. R = token suy luận / token pretrain. Ô xanh: test-time thắng; ô cam: mô hình lớn thắng.">
        <table className="grid">
          <thead><tr><th>Mô hình lớn</th><th>R</th><th>N cho phép</th><th>N dùng</th><th>Hiệu số [KTC 95%]</th>{[1, 2, 3, 4, 5].map((b) => <th key={b}>Nhóm {b}</th>)}</tr></thead>
          <tbody>
            {s.pretrain_vs_testtime.map((r, k) => (
              <tr key={k} className={k % 3 === 0 ? "sep" : ""}>
                <td>{k % 3 === 0 ? `${r.model} (${num(r.M)}×), greedy ${num(r.greedy)}%` : ""}</td>
                <td>{num(r.R, r.R < 1 ? 2 : 0)}</td>
                <td>{num(r.N_equal)}</td>
                <td>{r.N_used}{r.N_equal > 64 ? " (chặn)" : ""}</td>
                <td><Ci d={r.diff} lo={r.ci_low} hi={r.ci_high} /></td>
                {[1, 2, 3, 4, 5].map((b) => {
                  const v = r[`bin${b}`];
                  const a = Math.min(1, Math.abs(v) / 30);
                  const bg = v >= 0 ? `rgba(37,125,224,${0.08 + 0.5 * a})` : `rgba(244,114,48,${0.08 + 0.55 * a})`;
                  return <td key={b} style={{ background: bg }}>{signed(v)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="note">Chưa tính FLOPs của PRM (1,5B) vào phép quy đổi; điều này có lợi cho mô hình nhỏ.</p>
      </Section>

      <Section title="Cải tiến của nhóm"
        lead="Beam theo bậc 4 → 16 → 64: dừng khi điểm PRM cao nhất đủ cao, gộp phiếu theo PRM².">
        <table className="grid">
          <thead><tr><th>Biến thể</th><th>Độ chính xác</th><th>So với beam @64 [KTC 95%]</th><th>N TB</th><th>Token/câu</th></tr></thead>
          <tbody>
            {s.beam_improvements.filter((r) => r.questions !== "new_300").map((r, k) => (
              <tr key={k}>
                <td>{r.method.replace("cascade", "Theo bậc").replace("pooled PRM^2", "gộp PRM²").replace("beam N=64", "Beam N = 64 (gốc)")}</td>
                <td>{num(r.accuracy)}%</td>
                <td>{r.method === "beam N=64" ? "–" : <Ci d={r.diff} lo={r.ci_low} hi={r.ci_high} />}</td>
                <td>{num(r.mean_N)}</td>
                <td>{int0(r.mean_tokens)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>

      <Section title="Đối chiếu với bài báo gốc"
        lead={`Cùng MATH-500, nhưng khác mô hình giải (PaLM 2-S* → Qwen2.5-0,5B), PRM (tự huấn luyện → có sẵn) và ngân sách (256 → 64), nên so nhận định và mức lợi tương đối, không so độ chính xác tuyệt đối. ${claimsCount.ok || 0} khớp, ${claimsCount.part || 0} khớp một phần, ${claimsCount.no || 0} không khớp.`}>
        <table className="grid claims">
          <thead><tr><th>#</th><th>Nhận định của bài báo gốc</th><th>Nguồn</th><th>Kết quả của nhóm</th><th>Đánh giá</th></tr></thead>
          <tbody>
            {s.claims.map((r, k) => (
              <tr key={k}>
                <td>{k + 1}</td><td>{r[0]}</td><td className="muted">{r[1]}</td><td>{r[2]}</td>
                <td><span className={"badge " + verdictClass(r[3])}>{{ ok: "✓", part: "◐", no: "✗", na: "–" }[verdictClass(r[3])]} {r[3]}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </div>
  );
}

const int0 = (x) => Math.round(x).toLocaleString("vi-VN");
