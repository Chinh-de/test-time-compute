import { useEffect, useMemo, useState } from "react";
import MathText from "../Math.jsx";
import { SolutionView } from "./Journal.jsx";
import { BIN_NAMES, groupAnswers, href, int, num, pct, useJson, winner } from "../lib.js";

// Màn "Thí nghiệm": chạy lại từng chiến thuật trên một câu, có hoạt ảnh, dùng dữ liệu thật của q/<i>.json.

const PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#e5487f", "#14a3b8"];
const OTHER = "#b9c1cc";
const NOBOX = "#dfe3e8";
const TIERS = [4, 16, 64];
const M_OF = { 4: 2, 16: 4, 64: 8 };
const last = (a) => a[a.length - 1];

const METHODS = [
  { id: "maj", label: "Majority", how: "Sinh 64 lời giải độc lập, mỗi lời giải một phiếu cho đáp án của nó; đáp án nhiều phiếu nhất thắng. Không dùng PRM." },
  { id: "bon", label: "Best-of-N", how: "Cũng 64 lời giải đó, nhưng mỗi phiếu nặng bằng điểm PRM của lời giải; đáp án có tổng điểm cao nhất thắng." },
  { id: "beam", label: "Beam search", how: "PRM chấm sau từng bước. Mỗi vòng giữ N/M tiền tố điểm cao nhất, mỗi tiền tố sinh tiếp M bước. Cuối cùng bỏ phiếu như Best-of-N." },
  { id: "look", label: "Lookahead", how: "Như beam, nhưng trước khi chấm, mỗi tiền tố đi thử thêm 3 bước (nhiệt độ 0) và lấy điểm ở cuối đoạn thử. Phần đi thử bị bỏ đi." },
  { id: "cascade", label: "Beam tăng cấp", how: "Chạy beam N = 4; nếu điểm PRM cao nhất chưa đạt ngưỡng thì chạy N = 16, rồi N = 64. Gộp lời giải mọi bậc đã chạy, bỏ phiếu bằng điểm²." },
  { id: "co", label: "Chọn theo độ khó (CO)", how: "Đo độ khó của câu, xếp vào 1 trong 5 nhóm. Với mỗi ngân sách N, dùng chiến thuật tốt nhất của nhóm đó; chiến thuật được chọn trên một nửa số câu, đo trên nửa kia, lặp 20 lần chia đôi." },
];

// từ results/full500/by_difficulty.csv
const CO_ACC = { 4: 47.2, 16: 62.3, 64: 64.5 };
const BEAM_ACC = { 4: 48.0, 16: 62.4, 64: 65.0 };

const SPEEDS = [["Chậm", 0.5], ["Vừa", 1], ["Nhanh", 2], ["Tắt hoạt ảnh", 0]];

const plain = (s) => (s == null ? "–" : s
  .replace(/\\text\{([^}]*)\}/g, "$1")
  .replace(/\\d?frac\{([^}]*)\}\{([^}]*)\}/g, "$1/$2")
  .replace(/\\left|\\right|\\!|\\,|\\;/g, "")
  .replace(/\\sqrt/g, "√").replace(/\\pi/g, "π").replace(/\\infty/g, "∞")
  .replace(/[{}$]/g, "").replace(/\\/g, ""));
const short = (s, n = 11) => { const p = plain(s); return p.length > n ? p.slice(0, n - 1) + "…" : p; };

// ------------------------------------------------------------------ tiện ích

/** Mỗi đáp án giữ một màu cho mọi chiến thuật của câu này (theo số lần xuất hiện). */
function answerColors(q) {
  const cnt = new Map();
  const add = (a) => { if (a >= 0) cnt.set(a, (cnt.get(a) || 0) + 1); };
  q.samples.forEach((s) => add(s.a));
  for (const kind of ["beam", "look"]) for (const run of Object.values(q[kind])) run.fin.forEach((f) => add(f.a));
  const order = [...cnt.entries()].sort((x, y) => y[1] - x[1] || x[0] - y[0]).map(([a]) => a);
  const map = new Map(order.slice(0, PALETTE.length).map((a, k) => [a, PALETTE[k]]));
  return (a) => (a < 0 ? NOBOX : map.get(a) ?? OTHER);
}

function tierConf(run) {
  return run.fin.some((f) => f.a >= 0) ? Math.max(...run.fin.filter((f) => f.a >= 0).map((f) => f.s)) : 0;
}

function cascadeOf(q, t) {
  const conf = TIERS.map((n) => tierConf(q.beam[n]));
  let stop = 2;
  for (let k = 0; k < 3; k++) if (conf[k] >= t) { stop = k; break; }
  return { conf, stop };
}

/** Kết quả từng chiến thuật trên câu này, tính lại từ dữ liệu như script Python. */
function outcomes(q, t, beamN, lookN) {
  const sam = q.samples.map((s) => ({ a: s.a, s: last(s.s) }));
  const g = groupAnswers(sam, q.answers);
  const pick = (items, key) => winner(groupAnswers(items, q.answers), key);
  const fins = (run) => run.fin.map((f) => ({ a: f.a, s: f.s }));
  const { stop } = cascadeOf(q, t);
  const pooled = TIERS.slice(0, stop + 1).flatMap((n) => fins(q.beam[n]));
  return {
    maj: winner(g, "count"),
    bon: winner(g, "sum"),
    beam: pick(fins(q.beam[beamN]), "sum"),
    look: pick(fins(q.look[lookN]), "sum"),
    cascade: pick(pooled, "sq"),
  };
}

/** Bộ đếm pha của hoạt ảnh: pha k+1 bắt đầu sau tổng thời lượng các pha trước. */
function usePhase(durations, key, speed) {
  const [p, setP] = useState(0);
  const sig = durations.join(",");
  useEffect(() => {
    if (speed === 0) { setP(durations.length); return undefined; }
    setP(0);
    const ids = [];
    let at = 80;
    durations.forEach((d, k) => { ids.push(setTimeout(() => setP(k + 1), at)); at += d / speed; });
    return () => ids.forEach(clearTimeout);
  }, [key, speed, sig]); // eslint-disable-line react-hooks/exhaustive-deps
  return p;
}

const tr = (ms, speed, delay = 0) => (speed === 0 ? "none"
  : `transform ${ms / speed}ms cubic-bezier(.3,.7,.2,1) ${delay / speed}ms, opacity ${300 / speed}ms ${delay / speed}ms`);

// ------------------------------------------------------------------ bỏ phiếu: lời giải → cột đáp án

/**
 * items: [{a, s, ref}] với a là mã đáp án (-1 nếu không có \boxed), s là điểm PRM.
 * mode: count (majority) | sum (Best-of-N, beam) | sq (beam tăng cấp).
 * phase: 0 ẩn, 1 xếp lưới, 2 PRM chấm (chiều cao = điểm), 3 gom vào cột, 4 công bố.
 */
function VotePool({ items, answers, color, mode, phase, speed, onPick, picked }) {
  const W = 920, H = 430, base = 392, top = 170;
  const n = items.length;
  const cols = n <= 64 ? 16 : Math.ceil(n / 4);
  const cell = Math.min(32, 860 / cols);
  const gx0 = (W - cols * cell) / 2;
  const weight = (s) => (mode === "count" ? 1 : mode === "sum" ? s : s * s);

  const layout = useMemo(() => {
    const groups = groupAnswers(items.map((it) => ({ a: it.a, s: it.s })), answers);
    const val = (g) => (mode === "count" ? g.count : mode === "sum" ? g.sum : g.sq);
    const win = winner(groups, mode);
    const sorted = [...groups].sort((x, y) => val(y) - val(x) || x.idx[0] - y.idx[0]);
    const shown = sorted.slice(0, 6);
    const rest = sorted.slice(6);
    const columns = shown.map((g) => ({ key: g.a, a: g.a, label: short(g.show), ok: g.ok, v: val(g), idx: g.idx, win: win && g.a === win.a }));
    if (rest.length) columns.push({ key: "other", a: -2, label: `khác (${rest.length})`, ok: null, v: rest.reduce((s, g) => s + val(g), 0), idx: rest.flatMap((g) => g.idx), win: false });
    const nobox = items.map((it, k) => (it.a < 0 ? k : -1)).filter((k) => k >= 0);
    const cw = 74, gap = 22, pileW = nobox.length ? 90 : 0;
    const total = columns.length * cw + Math.max(0, columns.length - 1) * gap;
    const x0 = (W - total - pileW - (pileW ? 30 : 0)) / 2;
    const maxV = Math.max(1e-9, ...columns.map((c) => c.v));
    const unit = (base - top) / maxV;
    const pos = new Array(n);
    columns.forEach((c, j) => {
      c.x = x0 + j * (cw + gap);
      c.w = cw;
      let y = base;
      for (const k of c.idx) {
        const h = weight(items[k].s) * unit;
        y -= h;
        pos[k] = { x: c.x, y: y + (h > 3 ? 1 : 0), w: cw, h: Math.max(0, h > 3 ? h - 1 : h) };
      }
      c.top = y;
    });
    const px = x0 + total + 30;
    nobox.forEach((k, j) => { pos[k] = { x: px + (j % 6) * 15, y: base - 13 - Math.floor(j / 6) * 15, w: 12, h: 12 }; });
    const merged = new Set(rest.flatMap((g) => g.idx));
    return { columns, pos, nobox, px, win, merged };
  }, [items, answers, mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const unitLabel = mode === "count" ? (v) => int(v) : (v) => num(v, 2);
  return (
    <svg viewBox={`0 ${top - 52} ${W} ${H - top + 52}`} className="pool">
      {layout.columns.map((c) => (
        <g key={c.key} className="fade" style={{ opacity: phase >= 3 ? 1 : 0, transition: tr(500, speed) }}>
          <line x1={c.x - 6} x2={c.x + c.w + 6} y1={base} y2={base} stroke="#c9d1db" />
          <text x={c.x + c.w / 2} y={base + 18} textAnchor="middle" className={"lab" + (c.ok ? " good" : "")}>
            {c.ok === true ? "✓ " : c.ok === false ? "✗ " : ""}{c.label}
          </text>
        </g>
      ))}
      {layout.columns.map((c) => (
        <g key={"v" + c.key} style={{ opacity: phase >= 4 ? 1 : 0, transition: tr(500, speed) }}>
          <text x={c.x + c.w / 2} y={c.top - 8} textAnchor="middle" className="val">{unitLabel(c.v)}</text>
          {c.win && (
            <>
              <rect x={c.x - 7} y={c.top - 30} width={c.w + 14} height={base - c.top + 34} rx="8" fill="none" stroke="#191919" strokeWidth="2" />
              <text x={c.x + c.w / 2} y={c.top - 38} textAnchor="middle" className="win">▼ được chọn</text>
            </>
          )}
        </g>
      ))}
      {layout.nobox.length > 0 && (
        <text x={layout.px} y={base + 18} className="lab muted-t" style={{ opacity: phase >= 3 ? 1 : 0 }}>không có \boxed</text>
      )}
      {items.map((it, k) => {
        const col = k % cols, row = Math.floor(k / cols);
        const gw = cell - 5;
        let x = gx0 + col * cell + 2, y = top + 14 + row * cell + 2, w = gw, h = gw;
        if (phase >= 2 && mode !== "count" && it.a >= 0) { h = Math.max(2, gw * weight(it.s)); y += gw - h; }
        if (phase >= 2 && mode !== "count" && it.a < 0) { h = 3; y += gw - 3; }
        if (phase >= 3) ({ x, y, w, h } = layout.pos[k]);
        const delay = phase === 1 ? k * 9 : phase === 3 ? Math.min(k, 80) * 9 : 0;
        return (
          <g key={k} style={{ transform: `translate(${x}px, ${y}px) scale(${w}, ${h})`, opacity: phase >= 1 ? 1 : 0, transition: tr(850, speed, delay) }}
            onClick={() => onPick(it.ref)} className="chip">
            <rect width="1" height="1" fill={phase >= 3 && layout.merged.has(k) ? OTHER : color(it.a)} stroke={picked === it.ref ? "#191919" : "none"} strokeWidth="2" vectorEffect="non-scaling-stroke" />
            <title>{`${it.ref.title}\nđiểm PRM ${num(it.s, 3)} · đáp án ${it.a >= 0 ? plain(answers[it.a].show) : "không có"}`}</title>
          </g>
        );
      })}
    </svg>
  );
}

// ------------------------------------------------------------------ cây beam dựng lại từ lời giải cuối

function buildTree(fins, n, m) {
  const nodes = [{ id: 0, parent: -1, depth: 0, text: "", children: [], fins: [] }];
  fins.forEach((f, k) => {
    let cur = 0;
    for (const s of f.t.split("\n\n").filter((x) => x.trim())) {
      let c = nodes[cur].children.find((id) => nodes[id].text === s);
      if (c === undefined) {
        c = nodes.length;
        nodes.push({ id: c, parent: cur, depth: nodes[cur].depth + 1, text: s, children: [], fins: [] });
        nodes[cur].children.push(c);
      }
      cur = c;
    }
    nodes[cur].fins.push(k);
  });
  let slot = 0;
  const walk = (id) => {
    const nd = nodes[id];
    nd.finSlots = nd.fins.map(() => slot++);
    const ys = [...nd.finSlots, ...nd.children.map(walk)];
    nd.y = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : slot++;
    return nd.y;
  };
  walk(0);
  const depth = Math.max(...nodes.map((x) => x.depth));
  const width = new Array(depth + 1).fill(0);
  nodes.forEach((x) => { width[x.depth] += 1; });
  // nhánh bị cắt: mỗi vòng sinh N ứng viên từ các tiền tố được giữ (gốc sinh N, mỗi tiền tố sinh M),
  // phần không nằm trên đường tới lời giải cuối là bị PRM loại; dữ liệu không lưu nội dung các nhánh này
  nodes.forEach((x) => {
    const made = x.id === 0 ? n : x.children.length ? m : 0;
    x.ghosts = Math.max(0, made - x.children.length);
  });
  const pruned = nodes.reduce((t, x) => t + x.ghosts, 0);
  return { nodes, slots: slot, depth, width, pruned };
}

function SearchTree({ fins, answers, color, tree, reveal, showLeaves, speed, onPick, picked, hover, setHover, probing = false, look = false }) {
  const W = 920;
  const dy = Math.max(4, Math.min(13, 300 / Math.max(1, tree.slots)));
  const H = Math.max(180, tree.slots * dy + 40);
  const dx = Math.min(48, (W - 110) / Math.max(1, tree.depth + 1));
  const X = (d) => 30 + d * dx;
  const Y = (s) => 20 + s * dy;
  const { nodes } = tree;
  // lookahead: từ một ứng viên ở (x, y), đi thử 3 bước (nét chấm tím, cong lên trên) rồi PRM chấm ở cuối (hình thoi)
  const probe = (key, x, y, op) => {
    const pts = [1, 2, 3].map((j) => [x + j * dx * 0.42, y - 3 - j * 2.2]);
    return (
      <g key={key} className="probe" style={{ opacity: op, transition: speed ? `opacity ${300 / speed}ms` : "none" }}>
        <path d={`M${x},${y} ${pts.map(([a, b]) => `L${a},${b}`).join(" ")}`} fill="none" stroke="#7b4fd6" strokeWidth="1.3" strokeDasharray="2 2" />
        {pts.slice(0, 2).map(([a, b], j) => <circle key={j} cx={a} cy={b} r="1.6" fill="#7b4fd6" />)}
        <path d={`M${pts[2][0]},${pts[2][1] - 3.5} l3.5,3.5 l-3.5,3.5 l-3.5,-3.5 z`} fill="#7b4fd6" />
      </g>
    );
  };
  const probeOp = (d) => (look && probing && reveal === d ? 1 : 0);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="tree">
      {Array.from({ length: tree.depth + 1 }, (_, d) => (
        <text key={d} x={X(d)} y={12} textAnchor="middle" className="axis-t" style={{ opacity: d <= reveal ? 1 : 0.25 }}>{d === 0 ? "đề" : d}</text>
      ))}
      {nodes.filter((nd) => nd.ghosts > 0).map((nd) => {
        const g = nd.ghosts, d = nd.depth + 1;
        // xếp nhánh bị cắt xen kẽ trên/dưới, chừa khoảng trống quanh đường sống để không dính vào nét liền
        const gap = nd.id === 0 ? Math.max(3, Math.min(7, (H - 60) / (g + 2))) : 9;
        const off = (k) => (k % 2 ? 1 : -1) * (Math.floor(k / 2) + 1) * gap + (k % 2 ? 1 : -1) * (nd.id === 0 ? 0 : 4);
        const x1 = X(nd.depth), y1 = Y(nd.y), x2 = x1 + dx * 0.72;
        const op = reveal < d ? 0 : reveal === d ? 1 : 0.6;
        return (
          <g key={"g" + nd.id} className="ghost" style={{ opacity: op, transition: speed ? `opacity ${350 / speed}ms` : "none" }}
            onMouseEnter={() => setHover(`g${d}`)} onMouseLeave={() => setHover(null)}>
            {Array.from({ length: g }, (_, k) => {
              const y2 = Math.max(16, Math.min(H - 8, y1 + off(k)));
              return (
                <g key={k}>
                  <path d={`M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`} fill="none" stroke="#c3cad4" strokeWidth="1" strokeDasharray="3 3" />
                  {!(look && probing && reveal === d) && <text x={x2 + 1} y={y2 + 3.5} className="ghost-x">×</text>}
                  {look && probe(k, x2, y2, probeOp(d))}
                </g>
              );
            })}
            <title>{`${g} nhánh bị cắt ở bước ${d}: PRM chấm thấp nên không được giữ (không lưu log nội dung)`}</title>
          </g>
        );
      })}
      {nodes.slice(1).map((nd) => {
        const p = nodes[nd.parent];
        const x1 = X(p.depth), y1 = Y(p.y), x2 = X(nd.depth), y2 = Y(nd.y), mx = (x1 + x2) / 2;
        return (
          <path key={nd.id} d={`M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`} fill="none"
            stroke={hover === nd.id ? "#191919" : "#aeb8c4"} strokeWidth={hover === nd.id ? 2 : 1.2}
            style={{ opacity: nd.depth <= reveal ? 1 : 0, transition: speed ? `opacity ${250 / speed}ms` : "none" }} />
        );
      })}
      {nodes.map((nd) => (
        <circle key={"n" + nd.id} cx={X(nd.depth)} cy={Y(nd.y)} r={nd.id === 0 ? 6 : 3.2}
          fill={nd.id === 0 ? "#191919" : "#fff"} stroke="#6b7380" strokeWidth="1.4" className="node"
          style={{ opacity: nd.depth <= reveal ? 1 : 0, transition: speed ? `opacity ${250 / speed}ms` : "none" }}
          onMouseEnter={() => setHover(nd.id)} onMouseLeave={() => setHover(null)} />
      ))}
      {look && nodes.slice(1).map((nd) => probe("p" + nd.id, X(nd.depth), Y(nd.y), hover === nd.id ? 1 : probeOp(nd.depth)))}
      {nodes.flatMap((nd) => nd.fins.map((k, j) => {
        const f = fins[k];
        const sy = Y(nd.finSlots[j]);
        const sx = X(nd.depth) + 14;
        return (
          <g key={"f" + k} className="chip" onClick={() => onPick(k)}
            style={{ opacity: showLeaves ? 1 : 0, transition: speed ? `opacity ${300 / speed}ms ${Math.min(k, 60) * 8 / speed}ms` : "none" }}>
            <line x1={X(nd.depth)} y1={Y(nd.y)} x2={sx} y2={sy} stroke="#cfd6df" />
            <circle cx={sx} cy={sy} r={Math.max(2.5, Math.min(5, dy / 2 - 0.5))} fill={color(f.a)} stroke={picked === k ? "#191919" : "#fff"} strokeWidth={picked === k ? 2 : 1} />
            {dy >= 10 && <text x={sx + 9} y={sy + 4} className="leaf-t">{num(f.s, 2)} · {f.a >= 0 ? short(answers[f.a].show, 9) : "–"}</text>}
            <title>{`Lời giải #${k + 1}: điểm PRM ${num(f.s, 3)}, đáp án ${f.a >= 0 ? plain(answers[f.a].show) : "không có"}`}</title>
          </g>
        );
      }))}
    </svg>
  );
}

// ------------------------------------------------------------------ các màn chiến thuật

function Narration({ steps, at, result }) {
  const done = at >= steps.length;
  const k = Math.min(at, steps.length - 1);
  return (
    <div className={"cap" + (done && result ? " end" : "")}>
      <div className="cap-dots">
        {steps.map((st, j) => <span key={j} title={st} className={j < at ? "done" : j === at ? "now" : ""}>{j < at ? "✓" : j + 1}</span>)}
      </div>
      <div className="cap-text">{done && result ? result : <><b>Bước {k + 1}/{steps.length}</b> {steps[k]}</>}</div>
    </div>
  );
}

function Verdict({ g, extra }) {
  if (!g) return <span className="verdict bad">✗ Không có lời giải nào có đáp án → tính là sai{extra && <span className="muted"> · {extra}</span>}</span>;
  return (
    <span className={"verdict " + (g.ok ? "ok" : "bad")}>
      {g.ok ? "✓ Đúng" : "✗ Sai"}: chọn <MathText text={`$${g.show}$`} />{extra && <span className="muted"> · {extra}</span>}
    </span>
  );
}

function SamplesStage({ q, mode, speed, runKey, color, open, setOpen }) {
  const items = useMemo(() => q.samples.map((s, k) => ({
    a: s.a, s: last(s.s),
    ref: { id: `s${k}`, title: `Lời giải #${k + 1} · ${s.n} token${s.cut ? " · bị cắt" : ""}`, text: s.t, scores: s.s },
  })), [q]);
  const durations = mode === "count" ? [900, 10, 1300, 0] : [900, 1100, 1300, 0];
  const p = usePhase(durations, runKey, speed);
  const g = groupAnswers(items.map((it) => ({ a: it.a, s: it.s })), q.answers);
  const pick = winner(g, mode);
  const ties = mode === "count" && pick ? g.filter((x) => x.count === pick.count).length : 1;
  const right = q.samples.filter((s) => s.a >= 0 && q.answers[s.a].ok).length;
  const steps = mode === "count"
    ? ["Sinh 64 lời giải độc lập (nhiệt độ 0,8)", "Bỏ qua bước chấm: majority không dùng PRM", "Gom theo đáp án, mỗi lời giải một ô = một phiếu", "Chọn cột cao nhất (nhiều phiếu nhất)"]
    : ["Sinh 64 lời giải độc lập (nhiệt độ 0,8)", "PRM chấm từng lời giải: chiều cao ô = điểm bước cuối", "Gom theo đáp án, xếp chồng các ô: chiều cao cột = tổng điểm", "Chọn cột cao nhất (tổng điểm lớn nhất)"];
  return (
    <>
      <Narration steps={steps} at={p >= durations.length ? steps.length : Math.max(0, p - 1)}
        result={<Verdict g={pick} extra={ties > 1 ? `hoà phiếu giữa ${ties} đáp án, chọn đáp án xuất hiện trước` : `${mode === "count" ? pick?.count + " phiếu" : "tổng điểm " + num(pick?.sum ?? 0, 2)} · ${right}/64 lời giải đúng`} />} />
      <VotePool items={items} answers={q.answers} color={color} mode={mode} phase={p} speed={speed} onPick={setOpen} picked={open} />
      <p className="hint">Mỗi ô là một lời giải. Bấm vào ô để đọc từng bước.</p>
    </>
  );
}

function SearchStage({ q, kind, n, speed, runKey, color, open, setOpen }) {
  const run = q[kind][n];
  const tree = useMemo(() => buildTree(run.fin, n, M_OF[n]), [run, n]);
  const [hover, setHover] = useState(null);
  const items = useMemo(() => run.fin.map((f, k) => ({
    a: f.a, s: f.s,
    ref: { id: `${kind}${n}-${k}`, title: `${kind === "beam" ? "Beam" : "Lookahead"} N = ${n} · lời giải #${k + 1} · điểm PRM ${num(f.s, 3)}`, text: f.t },
  })), [run, kind, n]);
  const D = tree.depth;
  const look = kind === "look";
  // lookahead mỗi vòng có 2 nhịp: (1) mọi ứng viên đi thử 3 bước, (2) PRM chấm cuối đoạn thử rồi cắt
  const S = look ? 2 : 1, T = (D + 1) * S;
  const per = Math.max(look ? 220 : 90, (look ? 3600 : 1800) / T);
  const durations = [...Array(T).fill(per), 800, 700, 700, 1300, 0];
  const p = usePhase(durations, `${runKey}-${kind}-${n}`, speed);
  const reveal = p >= 1 && p <= T ? Math.floor((p - 1) / S) : p - 1 - (T - D - 1);
  const probing = look && p >= 1 && p <= T && (p - 1) % S === 0;
  const poolPhase = Math.max(0, p - (T + 1));
  const m = M_OF[n];
  const g = groupAnswers(items.map((it) => ({ a: it.a, s: it.s })), q.answers);
  const pick = winner(g, "sum");
  const steps = [
    `Vòng đầu: sinh ${n} bước đầu tiên khác nhau`,
    kind === "beam"
      ? `Mỗi vòng: PRM chấm, giữ ${n / m} tiền tố tốt nhất, mỗi tiền tố sinh ${m} bước tiếp`
      : probing
        ? `Mỗi vòng: mỗi ứng viên đi thử thêm 3 bước ở nhiệt độ 0 (nét chấm tím), PRM chấm ở cuối đoạn thử ◆`
        : `Mỗi vòng: giữ ${n / m} ứng viên có điểm ◆ cao nhất, bỏ đoạn đi thử, mỗi ứng viên sinh ${m} bước tiếp`,
    `Thu được ${run.fin.length} lời giải hoàn chỉnh (chấm ở bước cuối)`,
    "Gom theo đáp án, cộng điểm PRM (như Best-of-N)",
    "Chọn đáp án tổng điểm cao nhất",
  ];
  const at = p <= S ? 0 : p <= T ? 1 : poolPhase <= 1 ? 2 : poolPhase <= 3 ? 3 : 4 + (poolPhase >= 4 ? 1 : 0);
  const hv = typeof hover === "number" ? tree.nodes[hover] : null;
  const ghostAt = typeof hover === "string" ? Number(hover.slice(1)) : null;
  return (
    <>
      <Narration steps={steps} at={Math.min(at, steps.length)}
        result={<Verdict g={pick} extra={`${run.fin.length} lời giải cuối · ${int(run.tok)} token${kind === "look" ? " (kể cả phần đi thử)" : ""}`} />} />
          <SearchTree fins={run.fin} answers={q.answers} color={color} tree={tree} reveal={reveal} showLeaves={p >= T + 1} probing={probing} look={look}
            speed={speed} onPick={(k) => setOpen(items[k].ref)} picked={open && items.findIndex((it) => it.ref.id === open.id)} hover={hover} setHover={setHover} />
      <p className="hint">{hv && hv.id > 0
        ? <>Bước {hv.depth}{look && <span className="muted"> (nét chấm tím: đoạn đi thử 3 bước dùng để chấm điểm, đã bỏ, không lưu log)</span>}: <MathText text={hv.text.length > 220 ? hv.text.slice(0, 220) + "…" : hv.text} /></>
        : ghostAt != null
          ? <>✗ Bước {ghostAt}: nhánh bị cắt. PRM chấm thấp nên không được giữ; không lưu log nên không xem được nội dung.</>
          : <>Nét liền: hướng đi sống tới lời giải cuối (đọc được). Nét đứt ×: {tree.pruned} nhánh bị PRM cắt (không lưu log).{look && <> Khác beam: trước khi chấm, mỗi ứng viên đi thử 3 bước (nét chấm tím ◆), điểm lấy ở cuối đoạn thử; đoạn này bị bỏ nên không lưu log.</>} Di chuột lên nút để đọc bước, bấm lá để đọc lời giải.</>}</p>
      {p >= T + 2 && <VotePool items={items} answers={q.answers} color={color} mode="sum" phase={poolPhase} speed={speed} onPick={setOpen} picked={open} />}
    </>
  );
}

function CascadeStage({ q, t, speed, runKey, color, open, setOpen }) {
  const { conf, stop } = cascadeOf(q, t);
  const items = useMemo(() => TIERS.slice(0, stop + 1).flatMap((n) => q.beam[n].fin.map((f, k) => ({
    a: f.a, s: f.s,
    ref: { id: `c${n}-${k}`, title: `Bậc N = ${n} · lời giải #${k + 1} · điểm PRM ${num(f.s, 3)}`, text: f.t },
  }))), [q, stop]);
  const durations = [...Array(stop + 1).fill(0).flatMap(() => [1000, 800]), 700, 900, 1300, 0];
  const p = usePhase(durations, runKey, speed);
  const poolPhase = Math.max(0, p - 2 * (stop + 1));
  const g = groupAnswers(items.map((it) => ({ a: it.a, s: it.s })), q.answers);
  const pick = winner(g, "sq");
  const cost = TIERS.slice(0, stop + 1).reduce((s, n) => s + n, 0);
  const tok = TIERS.slice(0, stop + 1).reduce((s, n) => s + q.beam[n].tok, 0);
  const steps = [
    "Bậc 1: beam N = 4, lấy điểm PRM cao nhất",
    `Chưa đạt ${num(t, 2)} thì nâng lên N = 16, rồi N = 64`,
    "Gộp lời giải của mọi bậc đã chạy",
    "Bỏ phiếu: mỗi lời giải nặng bằng (điểm PRM)²",
    "Chọn đáp án tổng điểm² cao nhất",
  ];
  const at = p < 2 * (stop + 1) ? (p <= 2 ? 0 : 1) : poolPhase <= 1 ? 2 : poolPhase <= 3 ? 3 : 5;
  return (
    <>
      <Narration steps={steps} at={at} result={<Verdict g={pick} extra={`chi phí ${cost} lời giải (beam N = 64 tốn 64) · ${int(tok)} token`} />} />
          <div className="tiers">
            {TIERS.map((n, k) => {
              const ran = k <= stop, filled = p >= 2 * k + 1 && ran, decided = p >= 2 * k + 2 && ran;
              const pass = conf[k] >= t;
              return (
                <div key={n} className={"tier" + (!ran ? " off" : k === stop && decided ? " stop" : "")}>
                  <div className="tier-h">Bậc {k + 1} · beam N = {n}</div>
                  <div className="gauge">
                    <i style={{ height: `${filled ? 100 * conf[k] : 0}%`, transition: speed ? `height ${800 / speed}ms cubic-bezier(.3,.7,.2,1)` : "none" }} />
                    <b style={{ bottom: `${100 * t}%` }}><span>ngưỡng {num(t, 2)}</span></b>
                  </div>
                  <div className="tier-v">{filled ? num(conf[k], 3) : ran ? "…" : "–"}</div>
                  <div className="tier-s">
                    {!ran ? "không cần chạy" : !decided ? "đang chạy" : pass ? "✓ đạt ngưỡng → dừng" : k < 2 ? "✗ chưa đạt → nâng bậc" : "hết bậc → dừng"}
                  </div>
                  <div className="tier-c">{ran ? `chi phí cộng dồn ${TIERS.slice(0, k + 1).reduce((s, x) => s + x, 0)} lời giải` : ""}</div>
                </div>
              );
            })}
          </div>
          {poolPhase >= 1 && <VotePool items={items} answers={q.answers} color={color} mode="sq" phase={poolPhase} speed={speed} onPick={setOpen} picked={open} />}
    </>
  );
}

/** Kết quả của một lựa chọn CO ("Beam 16", "BoN 64") trên câu i: 1/0, hoặc kỳ vọng với Best-of-N. */
function coValue(idx, i, name) {
  const [kind, size] = name.split(" ");
  return kind === "Beam" ? Number(idx.ok[`beam${size}`][i]) : idx.exp.bon[size][i];
}

function CoStage({ q, idx, i, n, speed, runKey }) {
  const meta = idx.questions[i];
  const b = meta.bin - 1;
  const choices = idx.co[n][b];
  const durations = [1000, 1000, 1300, 0];
  const p = usePhase(durations, `${runKey}-${n}`, speed);
  const right = q.samples.filter((s) => s.a >= 0 && q.answers[s.a].ok).length;
  const meanPrm = q.samples.reduce((s, x) => s + last(x.s), 0) / q.samples.length;
  const value = choices.reduce((s, [name, share]) => s + share * coValue(idx, i, name), 0);
  const steps = [
    `Độ khó oracle: tỉ lệ đúng trong 64 lời giải → xếp 500 câu thành 5 nhóm 100 câu`,
    "Độ khó dự đoán (không cần đáp án): điểm PRM trung bình của 64 lời giải",
    `Ngân sách N = ${n}: nhóm này chọn chiến thuật nào qua 20 lần chia đôi`,
    "Áp chiến thuật được chọn cho câu này",
  ];
  const strip = (bin, label, value, show) => (
    <div className="bins">
      <div className="bins-l">{label}<b>{show ? value : "…"}</b></div>
      <div className="bins-row">
        {[1, 2, 3, 4, 5].map((k) => (
          <div key={k} className={"bin" + (show && k === bin ? " on" : "")}
            style={{ transition: speed ? `background ${400 / speed}ms, color ${400 / speed}ms` : "none" }}>
            {show && k === bin ? "● " : ""}Nhóm {k}{k === 1 ? " · dễ" : k === 5 ? " · khó" : ""}
          </div>
        ))}
      </div>
    </div>
  );
  return (
    <>
      <Narration steps={steps} at={p >= durations.length ? steps.length : Math.max(0, p - 1)} result={
        <span className={"verdict " + (value >= 0.5 ? "ok" : "bad")}>
          {value >= 0.5 ? "✓" : "✗"} CO ở N = {n}: {value === 1 ? "đúng" : value === 0 ? "sai" : `≈${pct(value, 0)}% đúng (theo tỉ lệ chọn)`}
          <span className="muted"> · cả 500 câu: CO {num(CO_ACC[n])}%, beam N = {n} {num(BEAM_ACC[n])}%</span>
        </span>} />
        <div className="co">
          {strip(meta.bin, "Oracle: lời giải đúng", `${right}/64 (${pct(right / 64)}%)`, p >= 1)}
          {strip(meta.pbin, "Dự đoán: PRM trung bình", num(meanPrm, 3), p >= 2)}
          <h4>Nhóm {meta.bin}, ngân sách N = {n}: tỉ lệ được chọn trong 20 lần chia đôi</h4>
          <div className="co-bars">
            {choices.map(([name, share]) => {
              const v = coValue(idx, i, name);
              return (
                <div key={name} className="co-row">
                  <span className="co-name">{name.replace("BoN", "Best-of-N").replace("Beam", "Beam N =")}</span>
                  <span className="co-track"><i style={{ width: `${p >= 3 ? 100 * share : 0}%`, transition: speed ? `width ${900 / speed}ms cubic-bezier(.3,.7,.2,1)` : "none" }} /></span>
                  <span className="co-share">{p >= 3 ? `${pct(share, 0)}%` : ""}</span>
                  <span className={"res " + (v >= 0.5 ? "ok" : "bad")} style={{ opacity: p >= 4 ? 1 : 0 }}>
                    {v === 1 ? "✓ đúng" : v === 0 ? "✗ sai" : `≈${pct(v, 0)}% đúng`}
                  </span>
                </div>
              );
            })}
          </div>
          <p className="hint">Dùng nhóm oracle như báo cáo. Best-of-N tính kỳ vọng qua 300 lần rút nên có thể là số lẻ.</p>
        </div>
    </>
  );
}

// ------------------------------------------------------------------ chọn câu trong 500 câu

const DEMO = [
  [113, "Mặc định: majority sai, Best-of-N và beam đúng, lookahead sai, beam tăng cấp dừng ngay bậc 1"],
  [200, "Beam N = 4 sai, beam tăng cấp phải lên bậc 2 mới đúng"],
  [4, "Đề có hình; chỉ beam N = 64 và beam tăng cấp (đi hết 3 bậc) đúng"],
  [334, "Hệ ba phương trình; majority sai, Best-of-N, beam và beam tăng cấp đúng, lookahead N = 4 sai"],
];
const MARKS = [["maj64", "Maj"], ["bon64", "BoN"], ["beam16", "B16"], ["look4", "LA4"], ["cascade", "Bậc"]];

function QuestionPicker({ idx, current, onPick, onClose }) {
  const [text, setText] = useState("");
  const [lv, setLv] = useState(0);
  const [bin, setBin] = useState(0);
  const [shortOnly, setShortOnly] = useState(true);
  const [cat, setCat] = useState(-1);
  const list = useMemo(() => {
    const t = text.trim().toLowerCase();
    return idx.questions.filter((q) => {
      if (lv && q.lv !== lv) return false;
      if (bin && q.bin !== bin) return false;
      if (shortOnly && (q.p.length > 260 || q.p.includes("[asy]"))) return false;
      if (cat >= 0 && !PICKS[cat][1](idx.ok, q.i)) return false;
      if (t && !(String(q.i) === t || q.p.toLowerCase().includes(t))) return false;
      return true;
    });
  }, [idx, text, lv, bin, shortOnly, cat]);
  return (
    <div className="picker">
      <div className="picker-head">
        <b>Chọn câu trong 500 câu MATH-500</b>
        <button className="x" onClick={onClose}>Đóng ✕</button>
      </div>
      <div className="picker-demo">
        {DEMO.map(([i, why]) => (
          <button key={i} className={i === current ? "on" : ""} onClick={() => onPick(i)}><b>#{i}</b> {why}</button>
        ))}
      </div>
      <div className="picker-filters">
        <input type="search" placeholder="Tìm số câu hoặc nội dung đề" value={text} onChange={(e) => setText(e.target.value)} />
        <select value={cat} onChange={(e) => setCat(Number(e.target.value))}>
          <option value={-1}>Mọi kết quả</option>
          {PICKS.map(([l], k) => <option key={k} value={k}>{l}</option>)}
        </select>
        <select value={lv} onChange={(e) => setLv(Number(e.target.value))}>
          <option value={0}>Mọi mức</option>{[1, 2, 3, 4, 5].map((l) => <option key={l} value={l}>Mức {l}</option>)}
        </select>
        <select value={bin} onChange={(e) => setBin(Number(e.target.value))}>
          <option value={0}>Mọi nhóm độ khó</option>{[1, 2, 3, 4, 5].map((b) => <option key={b} value={b}>Nhóm {b}</option>)}
        </select>
        <label className="check"><input type="checkbox" checked={shortOnly} onChange={(e) => setShortOnly(e.target.checked)} /> Chỉ đề ngắn, không có hình</label>
      </div>
      <div className="picker-cols"><span>{list.length} câu</span><span className="picker-marks">{MARKS.map(([, l]) => <i key={l}>{l}</i>)}</span></div>
      <ol className="picker-list">
        {list.map((q) => (
          <li key={q.i}>
            <button className={q.i === current ? "on" : ""} onClick={() => onPick(q.i)}>
              <span className="pk-id">#{q.i}</span>
              <span className="pk-p">{plain(q.p).replace(/\s+/g, " ").slice(0, 110)}</span>
              <span className="pk-meta">M{q.lv} · N{q.bin}</span>
              <span className="picker-marks">
                {MARKS.map(([k, l]) => <i key={k} className={idx.ok[k][q.i] >= 0.5 ? "ok" : "bad"} title={l}>{idx.ok[k][q.i] >= 0.5 ? "✓" : "✗"}</i>)}
              </span>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}

// ------------------------------------------------------------------ màn chính

const PICKS = [
  ["Majority sai, Best-of-N đúng", (o, i) => o.maj64[i] < 0.5 && o.bon64[i] >= 0.5],
  ["Best-of-N sai, beam N = 64 đúng", (o, i) => o.bon64[i] < 0.5 && o.beam64[i] === 1],
  ["Beam N = 64 sai, beam tăng cấp đúng", (o, i) => o.beam64[i] === 0 && o.cascade[i] === 1],
  ["Lookahead sai, beam cùng chi phí đúng", (o, i) => o.look16[i] === 0 && o.beam64[i] === 1],
  ["Mọi chiến thuật đều đúng", (o, i) => ["maj64", "bon64", "beam64", "look16", "cascade"].every((s) => o[s][i] >= 0.5)],
  ["Mọi chiến thuật đều sai", (o, i) => ["maj64", "bon64", "beam64", "look16", "cascade"].every((s) => o[s][i] < 0.5)],
];

export default function Experiment({ params }) {
  const { data: idx, error: e1 } = useJson("index.json");
  const i = params[0] == null ? 113 : Math.min(499, Math.max(0, Number(params[0]) || 0));
  const method = METHODS.some((m) => m.id === params[1]) ? params[1] : "maj";
  const nParam = Number(params[2]);
  const beamN = TIERS.includes(nParam) ? nParam : 16;
  const lookN = [4, 16].includes(nParam) ? nParam : 4;
  const coN = TIERS.includes(nParam) ? nParam : 64;
  const { data: q, error: e2 } = useJson(`q/${i}.json`);
  const [speed, setSpeed] = useState(() => (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : 1));
  const [runKey, setRunKey] = useState(0);
  const [open, setOpen] = useState(null);
  const [picking, setPicking] = useState(false);
  const go = (ii, m = method, n = nParam) => { window.location.hash = href("thi-nghiem", ii, m, ...(n ? [n] : [])); setOpen(null); };

  useEffect(() => { setOpen(null); }, [i, method, nParam]);
  const color = useMemo(() => (q ? answerColors(q) : () => OTHER), [q]);
  const res = useMemo(() => {
    if (!q || !idx) return null;
    const r = outcomes(q, idx.cascadeT, beamN, lookN);
    const v = idx.co[coN][idx.questions[i].bin - 1].reduce((s, [name, share]) => s + share * coValue(idx, i, name), 0);
    return { ...r, co: { ok: v >= 0.5 } };
  }, [q, idx, beamN, lookN, coN, i]);

  if (e1 || e2) return <p className="error">Không nạp được dữ liệu ({String((e1 || e2).message)}). Chạy <code>python scripts/export_web_data.py</code> để tạo dữ liệu.</p>;
  if (!idx) return <p className="muted pad">Đang nạp dữ liệu...</p>;
  const meta = idx.questions[i];
  const M = METHODS.find((m) => m.id === method);

  const k = METHODS.findIndex((m) => m.id === method);
  const prev = METHODS[k - 1], next = METHODS[k + 1];
  const nSeg = method === "beam" ? [TIERS, beamN, (n) => `N = ${n}`]
    : method === "look" ? [[4, 16], lookN, (n) => `N = ${n} · chi phí ${n * 4}`]
      : method === "co" ? [TIERS, coN, (n) => `N = ${n}`] : null;

  return (
    <div className="exp">
      <section className="qbar">
        <div className="qbar-l">
          <div className="qbar-nav">
            <button className="mini" onClick={() => go(Math.max(0, i - 1))} disabled={i === 0} title="Câu trước">←</button>
            <button className="qbtn" onClick={() => setPicking(true)}>Câu #{i} ▾</button>
            <button className="mini" onClick={() => go(Math.min(499, i + 1))} disabled={i === 499} title="Câu sau">→</button>
          </div>
          <div className="qbar-p">{q ? <MathText text={q.problem} /> : meta.p}</div>
        </div>
        <div className="qbar-r">
          <span className="qbar-k">Đáp án đúng</span>
          <b className="qbar-gold"><MathText text={`$${meta.gold}$`} /></b>
          <span className="qbar-k">Mức {meta.lv} · nhóm độ khó {meta.bin}</span>
        </div>
      </section>

      <nav className="methods">
        {METHODS.map((m, j) => {
          const r = res?.[m.id];
          return (
            <button key={m.id} className={m.id === method ? "on" : ""} onClick={() => go(i, m.id)}>
              <span className="m-k">{j + 1}</span>
              <span className="m-l">{m.label}</span>
              {r !== undefined && <span className={"m-r " + (r && r.ok ? "ok" : "bad")}>{r && r.ok ? "✓" : "✗"}</span>}
            </button>
          );
        })}
      </nav>

      <section className="panel stage">
        <div className="stage-head">
          <div className="stage-t">
            <h2>{M.label}</h2>
            {nSeg && <div className="seg">{nSeg[0].map((n) => <button key={n} className={n === nSeg[1] ? "on" : ""} onClick={() => go(i, method, n)}>{nSeg[2](n)}</button>)}</div>}
          </div>
          <div className="stage-ctrl">
            <select className="speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))} title="Tốc độ hoạt ảnh">
              {SPEEDS.map(([l, v]) => <option key={l} value={v}>{l}</option>)}
            </select>
            <button className="play" onClick={() => setRunKey((x) => x + 1)}>▶ Chạy lại</button>
          </div>
        </div>
        <p className="how">{M.how}</p>
        {!q ? <p className="muted pad">Đang nạp lời giải của câu #{i}…</p> : (
          method === "maj" ? <SamplesStage key={`m${i}`} q={q} mode="count" speed={speed} runKey={runKey} color={color} open={open} setOpen={setOpen} />
            : method === "bon" ? <SamplesStage key={`b${i}`} q={q} mode="sum" speed={speed} runKey={runKey} color={color} open={open} setOpen={setOpen} />
              : method === "beam" ? <SearchStage key={`s${i}${beamN}`} q={q} kind="beam" n={beamN} speed={speed} runKey={runKey} color={color} open={open} setOpen={setOpen} />
                : method === "look" ? <SearchStage key={`l${i}${lookN}`} q={q} kind="look" n={lookN} speed={speed} runKey={runKey} color={color} open={open} setOpen={setOpen} />
                  : method === "co" ? <CoStage key={`o${i}${coN}`} q={q} idx={idx} i={i} n={coN} speed={speed} runKey={runKey} />
                    : <CascadeStage key={`c${i}`} q={q} t={idx.cascadeT} speed={speed} runKey={runKey} color={color} open={open} setOpen={setOpen} />
        )}
        <div className="stage-foot">
          {prev ? <button className="mini" onClick={() => go(i, prev.id)}>← {prev.label}</button> : <span />}
          {next ? <button className="play" onClick={() => go(i, next.id)}>{next.label} →</button> : <span />}
        </div>
      </section>

      {picking && (
        <div className="modal" onClick={(e) => e.target === e.currentTarget && setPicking(false)}>
          <QuestionPicker idx={idx} current={i} onPick={(j) => { go(j); setPicking(false); }} onClose={() => setPicking(false)} />
        </div>
      )}

      {open && (
        <aside className="drawer">
          <SolutionView text={open.text} scores={open.scores} title={open.title} onClose={() => setOpen(null)} />
        </aside>
      )}
    </div>
  );
}
