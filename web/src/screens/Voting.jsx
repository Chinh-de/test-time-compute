import { useMemo, useState } from "react";
import MathText from "../Math.jsx";
import { useJson } from "../lib.js";

const NS = [1, 4, 16, 64];
const last = (s) => s.steps[s.steps.length - 1];
const lines = (t) => t.split("\n").filter((l) => l.trim());
const heat = (v) => (v === undefined ? "#aab3c0" : `hsl(${Math.round(120 * Math.max(0, Math.min(1, v)))},55%,42%)`);

function boxed(t) {
  const k = t.lastIndexOf("\\boxed{");
  if (k < 0) return "?";
  let d = 0;
  for (let j = k + 6; j < t.length; j++) {
    if (t[j] === "{") d++;
    else if (t[j] === "}" && --d === 0) return t.slice(k + 7, j);
  }
  return "?";
}

function pick(solutions, mode) {
  const groups = new Map();
  solutions.forEach((s) => {
    if (s.ans < 0) return;
    const g = groups.get(s.ans) || { value: 0, ok: s.ok };
    g.value += mode === "votes" ? 1 : s.steps[s.steps.length - 1];
    groups.set(s.ans, g);
  });
  let best = null;
  groups.forEach((g) => { if (!best || g.value > best.value) best = g; });
  return best;
}

function Verdict({ title, hint, result }) {
  const cls = !result ? "none" : result.ok ? "good" : "bad";
  return (
    <div className={"verdict " + cls}>
      <span className="v-title">{title}</span>
      <span className="v-big">{!result ? "Chưa có đáp án" : result.ok ? "ĐÚNG" : "SAI"}</span>
      <span className="v-hint">{hint}</span>
    </div>
  );
}

export default function Voting() {
  const { data, error } = useJson("questions.json");
  const [qi, setQi] = useState(0);
  const [n, setN] = useState(64);
  const [sel, setSel] = useState(null);
  const [blind, setBlind] = useState(false);
  const [openAns, setOpenAns] = useState(null);
  // ★ = câu mà ở N=64 bỏ phiếu chọn sai nhưng PRM chọn đúng
  const rescued = useMemo(() => (data ? data.map((d) => {
    const v = pick(d.solutions, "votes"), p = pick(d.solutions, "score");
    return !!v && !!p && !v.ok && p.ok;
  }) : []), [data]);
  const q = data ? data[qi] : null;
  const subset = useMemo(() => (q ? q.solutions.slice(0, n) : []), [q, n]);

  if (error) return <p className="error">Không nạp được dữ liệu: {String(error)}</p>;
  if (!data) return <p className="muted">Đang nạp dữ liệu...</p>;

  const votes = pick(subset, "votes");
  const score = pick(subset, "score");
  const right = subset.filter((s) => s.ok).length;
  const chosen = sel !== null && sel < n ? q.solutions[sel] : null;
  const gm = new Map();
  subset.forEach((s, idx) => {
    const g = gm.get(s.ans) || { ans: s.ans, text: s.ans < 0 ? "" : boxed(s.text), ok: s.ok, votes: 0, score: 0, idx: [] };
    g.votes++; g.score += s.ans < 0 ? 0 : last(s); g.idx.push(idx);
    gm.set(s.ans, g);
  });
  const groups = [...gm.values()].sort((a, b) => b.score - a.score);
  const maxVotes = Math.max(1, ...groups.map((g) => g.votes)), maxScore = Math.max(0.001, ...groups.map((g) => g.score));
  const order = subset.map((s, idx) => idx).sort((a, b) => last(subset[b]) - last(subset[a]));
  const best = order[0], worst = order[order.length - 1];
  const weakest = chosen ? chosen.steps.reduce((m, v, k, a) => (v < a[m] ? k : m), 0) : -1;
  const pickGroup = (g) => { setOpenAns(g.ans); setSel(g.idx.reduce((m, k) => (last(q.solutions[k]) > last(q.solutions[m]) ? k : m), g.idx[0])); };
  const jump = (k) => { setSel(k); setOpenAns(subset[k].ans); };
  const step = (d) => {
    const pool = openAns !== null ? (gm.get(openAns)?.idx || order) : order;
    const at = pool.indexOf(sel);
    jump(pool[(at + d + pool.length) % pool.length]);
  };

  return (
    <div className="block">
      <h2><span className="num">1</span> Một câu hỏi, nhiều lời giải</h2>
      <p className="lead">Model sinh N lời giải. Model viết nhiều lời giải khác nhau cho cùng một câu. Hai cách chọn đáp án cuối: <b>đếm phiếu</b> hoặc <b>tin điểm PRM</b>.</p>

      <div className="picker">
        {data.map((d, i) => (
          <button key={d.i} className={"pill" + (i === qi ? " on" : "")} onClick={() => { setQi(i); setSel(null); setOpenAns(null); }}>
            Câu {i + 1}{rescued[i] ? " ★" : ""}
          </button>
        ))}
      </div>
      <p className="muted small">★ là các câu mà (ở N=64) bỏ phiếu chọn sai nhưng PRM chọn đúng. Thử các câu này, rồi giảm N để thấy khi nào hai cách chọn bắt đầu khác nhau.</p>

      <div className="card problem"><MathText text={q.problem} /></div>

      <div className="nrow">
        <span>Số lời giải N:</span>
        {NS.map((v) => (
          <button key={v} className={"big-btn" + (n === v ? " on" : "")} onClick={() => { setN(v); setSel(null); setOpenAns(null); }}>{v}</button>
        ))}
        <span className="muted">{right}/{n} lời giải đúng</span>
      </div>

      <div className="verdicts">
        <Verdict title="Bỏ phiếu đa số" hint="chọn đáp án có nhiều lời giải nhất" result={votes} />
        <Verdict title="PRM Best-of-N" hint="chọn đáp án có tổng điểm PRM cao nhất" result={score} />
      </div>

      <label className="blind"><input type="checkbox" checked={blind} onChange={(e) => setBlind(e.target.checked)} /> Ẩn đúng/sai (để hỏi khán giả trước)</label>
      <h3>Các đáp án model đưa ra</h3>
      <p className="muted small">Mỗi hàng là một đáp án. Thanh xanh dương: số phiếu. Thanh cam: tổng điểm PRM. Bấm vào hàng để đọc lời giải dẫn tới đáp án đó.</p>
      <div className="groups">
        {groups.map((g) => (
          <button key={g.ans} className={"group" + (g.ans === openAns ? " on" : "")} onClick={() => pickGroup(g)}>
            <span className="g-ans">{g.ans < 0 ? "Không có đáp án" : <MathText text={"$" + g.text + "$"} />}</span>
            <span className="g-bars">
              <span className="g-bar"><i className="blue" style={{ width: (100 * g.votes / maxVotes) + "%" }} /><b>{g.votes} phiếu</b></span>
              <span className="g-bar"><i className="orange" style={{ width: (100 * g.score / maxScore) + "%" }} /><b>{g.score.toFixed(1)} điểm</b></span>
            </span>
            {!blind && g.ans >= 0 ? <span className={"g-tag " + (g.ok ? "good" : "bad")}>{g.ok ? "đúng" : "sai"}</span> : <span />}
          </button>
        ))}
      </div>
      {!blind && <p className="muted small">Đáp án đúng: <MathText text={"$" + q.gold + "$"} /></p>}

      {chosen && (
        <div className="card reader">
          <div className="reader-head">
            <b>Lời giải #{sel + 1} {!blind && <span className={chosen.ok ? "good-t" : "bad-t"}>({chosen.ok ? "đúng" : "sai"})</span>}</b>
            <span className="reader-nav">
              <button className="pill" onClick={() => jump(best)}>Điểm cao nhất</button>
              <button className="pill" onClick={() => jump(worst)}>Điểm thấp nhất</button>
              <button className="pill" onClick={() => step(-1)}>‹ Trước</button>
              <button className="pill" onClick={() => step(1)}>Sau ›</button>
            </span>
          </div>
          <p className="muted small">Điểm PRM cuối: <b>{last(chosen).toFixed(2)}</b>. Mỗi dòng là một bước; ô bên trái là điểm PRM của bước (xanh: tin, đỏ: nghi ngờ). Khung viền đậm là bước PRM nghi ngờ nhất.</p>
          <div className="steps">
            {lines(chosen.text).map((ln, k) => {
              const v = chosen.steps[k];
              return (
                <div key={k} className={"stp" + (k === weakest ? " weak" : "")}>
                  <span className="stp-score" style={{ background: heat(v) }}>{v === undefined ? "" : v.toFixed(2)}</span>
                  <div className="stp-text"><MathText text={ln} /></div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
