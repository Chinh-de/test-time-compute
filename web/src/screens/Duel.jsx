import { useEffect, useState } from "react";
import MathText from "../Math.jsx";
import { useJson } from "../lib.js";

const last = (s) => s.steps[s.steps.length - 1];
const lines = (t) => t.split("\n").filter((l) => l.trim());
const heat = (v) => `hsl(${Math.round(120 * Math.max(0, Math.min(1, v)))},55%,42%)`;
const rnd = (a) => a[Math.floor(Math.random() * a.length)];

function newRound(data) {
  for (let tries = 0; tries < 50; tries++) {
    const q = rnd(data);
    const good = q.solutions.filter((s) => s.ok), bad = q.solutions.filter((s) => !s.ok && s.ans >= 0);
    if (!good.length || !bad.length) continue;
    const g = rnd(good), b = rnd(bad), flip = Math.random() < 0.5;
    return { q, a: flip ? b : g, b: flip ? g : b };
  }
  return null;
}

export default function Duel() {
  const { data } = useJson("questions.json");
  const [round, setRound] = useState(null);
  const [pick, setPick] = useState(null);
  const [you, setYou] = useState([0, 0]);
  const [prm, setPrm] = useState([0, 0]);
  useEffect(() => { if (data && !round) setRound(newRound(data)); }, [data, round]);
  const cur = round;
  if (!data || !cur) return null;

  const answer = (side) => {
    if (pick) return;
    const mine = cur[side].ok, auto = last(cur.a) >= last(cur.b) ? cur.a.ok : cur.b.ok;
    setPick(side);
    setYou([you[0] + mine, you[1] + 1]);
    setPrm([prm[0] + auto, prm[1] + 1]);
  };
  const next = () => { setPick(null); setRound(newRound(data)); };

  const card = (side, label) => {
    const s = cur[side];
    return (
      <div className={"duel-col" + (pick ? (s.ok ? " good" : " bad") : "")}>
        <div className="duel-head">
          <b>Lời giải {label}</b>
          {pick && <span className={s.ok ? "good-t" : "bad-t"}>{s.ok ? "ĐÚNG" : "SAI"} · PRM {last(s).toFixed(2)}</span>}
        </div>
        <div className="steps short">
          {lines(s.text).map((ln, k) => (
            <div key={k} className="stp">
              <span className="stp-score" style={{ background: pick ? heat(s.steps[k] ?? 0) : "#cfd5de", color: pick ? "#fff" : "#cfd5de" }}>
                {pick && s.steps[k] !== undefined ? s.steps[k].toFixed(2) : "·"}
              </span>
              <div className="stp-text"><MathText text={ln} /></div>
            </div>
          ))}
        </div>
        <button className="big-btn wide" disabled={!!pick} onClick={() => answer(side)}>Tôi chọn {label}</button>
      </div>
    );
  };

  return (
    <div className="block">
      <h2><span className="num">★</span> Thử thách: bạn có giỏi hơn PRM không?</h2>
      <p className="lead">Hai lời giải của cùng một câu hỏi, một đúng một sai (cùng do model 0.5B viết). Đọc và chọn lời giải đúng. Sau khi chọn, điểm PRM từng bước được hiện ra.</p>
      <div className="card problem"><MathText text={cur.q.problem} /></div>
      <div className="duel">{card("a", "A")}{card("b", "B")}</div>
      <div className="nrow">
        <span className="tally">Bạn: <b>{you[0]}/{you[1]}</b></span>
        <span className="tally">PRM (chọn bên điểm cao hơn): <b>{prm[0]}/{prm[1]}</b></span>
        <button className="big-btn" disabled={!pick} onClick={next}>Câu tiếp</button>
      </div>
    </div>
  );
}
