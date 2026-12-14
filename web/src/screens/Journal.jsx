import { useMemo, useState } from "react";
import MathText from "../Math.jsx";
import { BIN_NAMES, groupAnswers, href, int, num, pct, useJson, winner } from "../lib.js";

const STRIP = ["maj64", "bon64", "beam64", "look16", "cascade", "greedy7B"];
const STRIP_SHORT = ["Maj", "BoN", "B64", "LA16", "Bậc", "7B"];
// bỏ \text{...} để log dễ đọc
const plain = (s) => (s == null ? "(không có)" : s.replace(/\\text\{([^}]*)\}/g, "$1"));
const last = (a) => a[a.length - 1];
const heat = (v) => `hsl(${Math.round(120 * Math.max(0, Math.min(1, v)))},50%,40%)`;

export function Res({ v, compact }) {
  if (v == null) return <span className="res na">–</span>;
  if (v === 1) return <span className="res ok">✓{compact ? "" : " Đúng"}</span>;
  if (v === 0) return <span className="res bad">✗{compact ? "" : " Sai"}</span>;
  return <span className="res part" title="hoà phiếu: kết quả phụ thuộc thứ tự lời giải; giá trị là tỉ lệ đúng qua 300 lần xáo">≈{pct(v, 0)}%{compact ? "" : " đúng"}</span>;
}

function Ans({ show }) {
  if (show == null) return <span className="muted">(không có \boxed)</span>;
  return <MathText text={`$${show}$`} />;
}

// ------------------------------------------------------------------ danh sách câu

function QuestionList({ idx, selected, filters, setFilters }) {
  const { questions, ok, strategies } = idx;
  const list = useMemo(() => {
    const text = filters.q.trim().toLowerCase();
    return questions.filter((q) => {
      if (filters.lv && q.lv !== filters.lv) return false;
      if (filters.bin && q.bin !== filters.bin) return false;
      if (filters.strat) {
        const v = ok[filters.strat][q.i];
        if (filters.outcome === "ok" && v < 0.5) return false;
        if (filters.outcome === "bad" && v >= 0.5) return false;
      }
      if (filters.split) {
        const vs = STRIP.map((s) => ok[s][q.i] >= 0.5);
        if (vs.every(Boolean) || !vs.some(Boolean)) return false;
      }
      if (text && !(String(q.i) === text || q.p.toLowerCase().includes(text))) return false;
      return true;
    });
  }, [questions, ok, filters]);
  const set = (k) => (e) => setFilters({ ...filters, [k]: e.target.type === "checkbox" ? e.target.checked : (["lv", "bin"].includes(k) ? Number(e.target.value) : e.target.value) });

  return (
    <aside className="side">
      <div className="filters">
        <input type="search" placeholder="Tìm số câu hoặc nội dung đề" value={filters.q} onChange={set("q")} />
        <div className="frow">
          <select value={filters.lv} onChange={set("lv")}>
            <option value={0}>Mọi mức</option>{[1, 2, 3, 4, 5].map((l) => <option key={l} value={l}>Mức {l}</option>)}
          </select>
          <select value={filters.bin} onChange={set("bin")}>
            <option value={0}>Mọi nhóm độ khó</option>{[1, 2, 3, 4, 5].map((b) => <option key={b} value={b}>Nhóm {b}</option>)}
          </select>
        </div>
        <div className="frow">
          <select value={filters.strat} onChange={set("strat")}>
            <option value="">Lọc theo chiến thuật...</option>
            {strategies.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
          </select>
          <select value={filters.outcome} onChange={set("outcome")} disabled={!filters.strat}>
            <option value="ok">đúng</option><option value="bad">sai</option>
          </select>
        </div>
        <label className="check"><input type="checkbox" checked={filters.split} onChange={set("split")} /> Chỉ câu mà các chiến thuật cho kết quả khác nhau</label>
      </div>
      <div className="strip-head">
        <span>{list.length} câu</span>
        <span className="strip-legend">{STRIP.map((s, k) => <i key={s} title={strategies.find((x) => x.id === s).label}>{STRIP_SHORT[k]}</i>)}</span>
      </div>
      <ol className="qlist">
        {list.map((q) => (
          <li key={q.i}>
            <a href={href("nhat-ky", q.i)} className={q.i === selected ? "on" : ""}>
              <span className="q-id">#{q.i}</span>
              <span className="q-meta" title={`Mức ${q.lv}, nhóm độ khó ${q.bin}`}>M{q.lv}·N{q.bin}</span>
              <span className="q-strip">
                {STRIP.map((s) => {
                  const v = ok[s][q.i];
                  return <i key={s} className={v === 1 ? "ok" : v === 0 ? "bad" : "part"} />;
                })}
              </span>
            </a>
          </li>
        ))}
      </ol>
    </aside>
  );
}

// ------------------------------------------------------------------ các khối log

function Console({ lines }) {
  return (
    <pre className="console">{lines.map((l, k) => (
      <span key={k} className={l[0] === "$" ? "cmd" : l[0] === "→" ? "out" : ""}>{l}{"\n"}</span>
    ))}</pre>
  );
}

export function SolutionView({ text, scores, title, onClose }) {
  const lines = text.split("\n").filter((l) => l.trim());
  const aligned = scores && lines.length === scores.length;
  return (
    <div className="solution">
      <div className="sol-head"><b>{title}</b>{onClose && <button className="x" onClick={onClose}>Đóng ✕</button>}</div>
      {aligned ? (
        <div className="steps">
          {lines.map((l, k) => (
            <div key={k} className="stp">
              <span className="stp-score" style={{ background: heat(scores[k]) }} title={`Điểm PRM sau bước ${k + 1}`}>{num(scores[k], 2)}</span>
              <span className="stp-text"><MathText text={l} /></span>
            </div>
          ))}
        </div>
      ) : (
        <div className="plain"><MathText text={text} /></div>
      )}
      {!scores && <p className="muted small">Kết quả search chỉ lưu điểm PRM ở bước cuối của lời giải.</p>}
    </div>
  );
}

function Groups({ groups, cols, picks }) {
  const max = Object.fromEntries(cols.map(([k]) => [k, Math.max(1e-9, ...groups.map((g) => g[k]))]));
  return (
    <table className="grid groups">
      <thead><tr><th>Đáp án</th>{cols.map(([k, l]) => <th key={k}>{l}</th>)}<th>Đúng?</th><th>Được chọn bởi</th></tr></thead>
      <tbody>
        {groups.map((g) => (
          <tr key={g.a}>
            <td className="ans"><Ans show={g.show} /></td>
            {cols.map(([k, , d]) => (
              <td key={k}>
                <div className="barcell">
                  <span className="bar"><i style={{ width: `${(100 * g[k]) / max[k]}%` }} /></span>
                  <span>{d === 0 ? g[k] : num(g[k], d)}</span>
                </div>
              </td>
            ))}
            <td><Res v={g.ok ? 1 : 0} compact /></td>
            <td className="small">{picks.filter(([, w]) => w && w.a === g.a).map(([l]) => <span key={l} className="tag">{l}</span>)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SamplesBlock({ q, idx }) {
  const [open, setOpen] = useState(null);
  const items = q.samples.map((s) => ({ a: s.a, s: last(s.s) }));
  const groups = groupAnswers(items, q.answers).sort((a, b) => b.sum - a.sum);
  const maj = winner(groupAnswers(items, q.answers), "count");
  const bon = winner(groupAnswers(items, q.answers), "sum");
  let naiveIdx = -1;
  items.forEach((it, k) => { if (it.a >= 0 && (naiveIdx < 0 || it.s > items[naiveIdx].s)) naiveIdx = k; });
  const naive = naiveIdx >= 0 ? groups.find((g) => g.a === items[naiveIdx].a) : null;
  const right = q.samples.filter((s) => s.a >= 0 && q.answers[s.a].ok).length;
  const nobox = q.samples.filter((s) => s.a < 0).length;
  const cut = q.samples.filter((s) => s.cut).length;
  const tok = q.samples.reduce((t, s) => t + s.n, 0);
  const ties = maj ? groups.filter((g) => g.count === maj.count) : [];
  const expMaj = idx.ok.maj64[q.i];

  const lines = [
    "$ sinh 64 lời giải độc lập (Qwen2.5-0.5B, nhiệt độ 0,8, tối đa 1024 token)",
    `  ${int(tok)} token; ${cut} lời giải bị cắt; ${nobox} lời giải không có \\boxed{}`,
    `  ${right}/64 lời giải đúng (pass@1 của câu này = ${pct(right / 64)}%)`,
    "$ PRM chấm từng bước; điểm lời giải = điểm bước cuối",
    `$ gom theo đáp án: ${groups.length} đáp án khác nhau`,
    maj ? `→ majority: đáp án ${plain(maj.show)} với ${maj.count} phiếu ${maj.ok ? "✓" : "✗"}` : "→ majority: không có đáp án",
  ];
  if (ties.length > 1) lines.push(`  hoà phiếu giữa ${ties.length} đáp án → kết quả phụ thuộc thứ tự lời giải; tính kỳ vọng: ${pct(expMaj, 0)}% đúng`);
  lines.push(bon ? `→ Best-of-N có trọng số: đáp án ${plain(bon.show)} với tổng điểm ${num(bon.sum, 2)} ${bon.ok ? "✓" : "✗"}` : "→ Best-of-N: không có đáp án");
  if (naive) lines.push(`→ PRM cao nhất: lời giải #${naiveIdx + 1} (điểm ${num(items[naiveIdx].s, 3)}) → ${plain(naive.show)} ${naive.ok ? "✓" : "✗"}`);

  const order = q.samples.map((s, k) => k);
  return (
    <>
      <Console lines={lines} />
      <Groups groups={groups} cols={[["count", "Số phiếu", 0], ["sum", "Tổng điểm PRM", 2], ["max", "Điểm cao nhất", 3]]}
        picks={[["Majority", maj], ["Best-of-N", bon], ["PRM cao nhất", naive]]} />
      <p className="muted small">64 lời giải; số trên ô là điểm PRM bước cuối × 100. Bấm một ô để đọc lời giải và điểm từng bước.</p>
      <div className="dots">
        {order.map((k) => {
          const s = q.samples[k];
          const good = s.a >= 0 && q.answers[s.a].ok;
          return (
            <button key={k} className={"dot " + (good ? "ok" : "bad") + (open === k ? " sel" : "")} onClick={() => setOpen(open === k ? null : k)}
              title={`#${k + 1}: ${good ? "đúng" : "sai"}, điểm ${num(last(s.s), 3)}${s.cut ? ", bị cắt" : ""}`}>
              {good ? "✓" : "✗"} {Math.round(100 * last(s.s))}
            </button>
          );
        })}
      </div>
      {open != null && (
        <SolutionView text={q.samples[open].t} scores={q.samples[open].s} onClose={() => setOpen(null)}
          title={`Lời giải #${open + 1} · ${q.samples[open].n} token${q.samples[open].cut ? " · bị cắt" : ""} · đáp án: ${q.samples[open].a >= 0 ? q.answers[q.samples[open].a].show : "không có"}`} />
      )}
    </>
  );
}

function SearchBlock({ q, run, kind, n }) {
  const [open, setOpen] = useState(null);
  const [all, setAll] = useState(false);
  const items = run.fin.map((f) => ({ a: f.a, s: f.s }));
  const groups = groupAnswers(items, q.answers);
  const pick = winner(groups, "sum");
  const sorted = run.fin.map((f, k) => ({ ...f, k })).sort((a, b) => b.s - a.s);
  const shown = all ? sorted : sorted.slice(0, 8);
  const m = { 4: 2, 16: 4, 64: 8 }[n];
  const lines = [
    kind === "beam"
      ? `$ beam search N = ${n}, M = ${m}: mỗi vòng giữ ${n / m} tiền tố điểm PRM cao nhất, mỗi tiền tố sinh ${m} bước tiếp`
      : `$ lookahead N = ${n}, M = ${m}, k = 3: mỗi tiền tố đi thử 3 bước (nhiệt độ 0) rồi mới chấm PRM`,
    `  ${int(run.tok)} token sinh ra; ${run.fin.length} lời giải hoàn chỉnh; ${run.fin.filter((f) => f.a < 0).length} không có \\boxed{}`,
    `$ gom theo đáp án, cộng điểm PRM bước cuối: ${groups.length} đáp án`,
    pick ? `→ chọn ${plain(pick.show)} (tổng ${num(pick.sum, 2)}) ${pick.ok ? "✓" : "✗"}` : "→ không có đáp án nào → tính là sai ✗",
  ];
  return (
    <>
      <Console lines={lines} />
      {groups.length > 0 && <Groups groups={[...groups].sort((a, b) => b.sum - a.sum)} cols={[["count", "Số lời giải", 0], ["sum", "Tổng điểm PRM", 2]]} picks={[["Chọn", pick]]} />}
      <table className="grid finals">
        <thead><tr><th>#</th><th>Điểm PRM</th><th>Đáp án</th><th>Đúng?</th><th /></tr></thead>
        <tbody>
          {shown.map((f) => (
            <tr key={f.k} className={open === f.k ? "on" : ""}>
              <td>{f.k + 1}</td><td>{num(f.s, 3)}</td>
              <td className="ans"><Ans show={f.a >= 0 ? q.answers[f.a].show : null} /></td>
              <td><Res v={f.a >= 0 && q.answers[f.a].ok ? 1 : 0} compact /></td>
              <td><button className="mini" onClick={() => setOpen(open === f.k ? null : f.k)}>{open === f.k ? "Ẩn" : "Đọc"}</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      {sorted.length > 8 && <button className="mini" onClick={() => setAll(!all)}>{all ? "Thu gọn" : `Xem đủ ${sorted.length} lời giải`}</button>}
      {open != null && <SolutionView text={run.fin[open].t} title={`Lời giải #${open + 1} · điểm ${num(run.fin[open].s, 3)}`} onClose={() => setOpen(null)} />}
    </>
  );
}

function CascadeBlock({ q, t }) {
  const tiers = [4, 16, 64];
  const lines = [`$ beam theo bậc: chạy beam N = 4, nếu điểm PRM cao nhất < ${num(t, 2)} thì chạy thêm N = 16, rồi N = 64`];
  let stop = 2, tokens = 0, solutions = 0;
  for (let k = 0; k < 3; k++) {
    const run = q.beam[tiers[k]];
    const has = run.fin.some((f) => f.a >= 0);
    const conf = has ? Math.max(...run.fin.map((f) => f.s)) : 0;
    tokens += run.tok; solutions += tiers[k];
    const pass = conf >= t;
    lines.push(`  bậc ${k + 1}: beam N = ${tiers[k]} → điểm cao nhất ${num(conf, 3)} ${pass ? "≥" : "<"} ${num(t, 2)}`
      + (pass ? " → dừng" : k < 2 ? " → nâng bậc" : " → hết bậc, dừng"));
    if (pass) { stop = k; break; }
  }
  const items = tiers.slice(0, stop + 1).flatMap((n) => q.beam[n].fin.map((f) => ({ a: f.a, s: f.s })));
  const groups = groupAnswers(items, q.answers);
  const pick = winner(groups, "sq");
  lines.push(`$ gộp ${items.length} lời giải của ${stop + 1} bậc, mỗi lời giải bỏ phiếu bằng (điểm PRM)²`);
  lines.push(pick ? `→ chọn ${plain(pick.show)} (tổng PRM² ${num(pick.sq, 2)}) ${pick.ok ? "✓" : "✗"}` : "→ không có đáp án ✗");
  lines.push(`  chi phí: ${solutions} lời giải (cộng dồn các bậc), ${int(tokens)} token`);
  return (
    <>
      <Console lines={lines} />
      {groups.length > 0 && <Groups groups={[...groups].sort((a, b) => b.sq - a.sq)} cols={[["count", "Số lời giải", 0], ["sq", "Tổng PRM²", 2]]} picks={[["Chọn", pick]]} />}
      <p className="muted small">Ngưỡng {num(t, 2)} cố định cho cả 500 câu. Số trong báo cáo (68,3%) là kiểm định chéo nên chênh nhẹ.</p>
    </>
  );
}

function OptimalBlock({ q, idx }) {
  const b = q.bin - 1;
  const value = (name, n) => {
    const [kind, size] = name.split(" ");
    return kind === "Beam" ? Number(idx.ok[`beam${size}`][q.i]) : idx.exp.bon[size][q.i];
  };
  const lines = [
    `$ độ khó oracle: ${pct(idx.questions[q.i].rate)}% lời giải đúng trong 64 → ${BIN_NAMES[q.bin]}`,
    `$ độ khó dự đoán (điểm PRM trung bình, không cần đáp án): nhóm ${q.pbin}`,
    "$ compute-optimal: với mỗi ngân sách, chọn phương pháp tốt nhất của nhóm trên một nửa số câu (20 lần chia đôi)",
  ];
  [4, 16, 64].forEach((n) => {
    const choices = idx.co[n][b];
    const top = choices[0];
    lines.push(`→ N = ${n}: nhóm ${q.bin} chọn ${choices.map(([m, s]) => `${m} (${pct(s, 0)}%)`).join(", ")}`);
    lines.push(`  với câu này, ${top[0]} cho ${value(top[0]) === 1 ? "✓ đúng" : value(top[0]) === 0 ? "✗ sai" : `≈${pct(value(top[0]), 0)}% đúng`}`);
  });
  return <Console lines={lines} />;
}

function GreedyBlock({ q }) {
  const [open, setOpen] = useState(null);
  return (
    <>
      <table className="grid">
        <thead><tr><th>Mô hình (greedy)</th><th>Đáp án</th><th>Đúng?</th><th>Token</th><th /></tr></thead>
        <tbody>
          {Object.entries(q.greedy).map(([size, g]) => (
            <tr key={size}>
              <td>Qwen2.5-{size}</td>
              <td className="ans"><Ans show={g.a >= 0 ? q.answers[g.a].show : null} /></td>
              <td><Res v={g.a >= 0 && q.answers[g.a].ok ? 1 : 0} compact /></td>
              <td>{g.n}{g.cut ? " (bị cắt)" : ""}</td>
              <td><button className="mini" onClick={() => setOpen(open === size ? null : size)}>{open === size ? "Ẩn" : "Đọc"}</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      {open && <SolutionView text={q.greedy[open].t} title={`Qwen2.5-${open}, greedy`} onClose={() => setOpen(null)} />}
    </>
  );
}

function Tabs({ items, children }) {
  const [k, setK] = useState(0);
  return (
    <>
      <div className="subtabs">{items.map((l, j) => <button key={l} className={j === k ? "on" : ""} onClick={() => setK(j)}>{l}</button>)}</div>
      {children(k)}
    </>
  );
}

// ------------------------------------------------------------------ chi tiết một câu

function QuestionLog({ i, idx }) {
  const { data: q, error } = useJson(`q/${i}.json`);
  const meta = idx.questions[i];
  if (error) return <p className="error">Không nạp được q/{i}.json ({String(error.message)}). Chạy <code>python scripts/export_web_data.py</code> để tạo dữ liệu từng câu.</p>;
  return (
    <div className="stack">
      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>Câu #{i}</h2>
            <p className="lead">Mức {meta.lv} · {BIN_NAMES[meta.bin]} (dự đoán: nhóm {meta.pbin}) · {pct(meta.rate)}% lời giải đúng</p>
          </div>
          <div className="nav-btns">
            {i > 0 && <a className="link-btn" href={href("nhat-ky", i - 1)}>← #{i - 1}</a>}
            {i < 499 && <a className="link-btn" href={href("nhat-ky", i + 1)}>#{i + 1} →</a>}
          </div>
        </div>
        <div className="problem">{q ? <MathText text={q.problem} /> : meta.p}</div>
        <p className="gold">Đáp án chuẩn: <MathText text={`$${meta.gold}$`} /></p>
        <table className="grid score">
          <thead><tr><th>Chiến thuật</th><th>Kết quả</th><th>Token</th><th>Cách làm</th></tr></thead>
          <tbody>
            {idx.strategies.map((s) => (
              <tr key={s.id}>
                <td>{s.label}</td>
                <td><Res v={idx.ok[s.id][i]} /></td>
                <td>{int(idx.tok[s.id][i])}</td>
                <td className="muted small">{s.desc}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!q ? <p className="muted pad">Đang nạp lời giải của câu #{i}...</p> : (
        <>
          <div className="panel"><h3 className="first">1. Lời giải độc lập: majority, Best-of-N, PRM cao nhất</h3><SamplesBlock q={q} idx={idx} /></div>
          <div className="panel">
            <h3 className="first">2. Beam search</h3>
            <Tabs items={["N = 4", "N = 16", "N = 64"]}>{(k) => <SearchBlock key={k} q={q} kind="beam" n={[4, 16, 64][k]} run={q.beam[[4, 16, 64][k]]} />}</Tabs>
          </div>
          <div className="panel">
            <h3 className="first">3. Lookahead search</h3>
            <Tabs items={["N = 4 (chi phí 16)", "N = 16 (chi phí 64)"]}>{(k) => <SearchBlock key={k} q={q} kind="look" n={[4, 16][k]} run={q.look[[4, 16][k]]} />}</Tabs>
          </div>
          <div className="panel"><h3 className="first">4. Beam theo bậc (cải tiến)</h3><CascadeBlock q={q} t={idx.cascadeT} /></div>
          <div className="panel"><h3 className="first">5. Compute-optimal theo độ khó</h3><OptimalBlock q={q} idx={idx} /></div>
          <div className="panel"><h3 className="first">6. Mô hình lớn hơn, giải greedy</h3><GreedyBlock q={q} /></div>
        </>
      )}
    </div>
  );
}

export default function Journal({ params }) {
  const { data: idx, error } = useJson("index.json");
  const [filters, setFilters] = useState({ q: "", lv: 0, bin: 0, set: "all", strat: "", outcome: "bad", split: false });
  if (error) return <p className="error">Không nạp được index.json: {String(error.message)}</p>;
  if (!idx) return <p className="muted pad">Đang nạp dữ liệu...</p>;
  const i = Math.min(499, Math.max(0, Number(params[0] ?? 0) || 0));
  return (
    <div className="split">
      <QuestionList idx={idx} selected={i} filters={filters} setFilters={setFilters} />
      <section className="detail"><QuestionLog key={i} i={i} idx={idx} /></section>
    </div>
  );
}
