import { useEffect, useState, useSyncExternalStore } from "react";

// ---------- nạp dữ liệu (có cache, mỗi file chỉ tải một lần) ----------
const cache = new Map();

export function loadJson(path) {
  if (!cache.has(path)) {
    const p = fetch(`./data/${path}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${path}: HTTP ${r.status}`))));
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return cache.get(path);
}

export function useJson(path) {
  const [state, setState] = useState({ data: null, error: null, path: null });
  useEffect(() => {
    if (path == null) return undefined;
    let live = true;
    loadJson(path).then(
      (data) => live && setState({ data, error: null, path }),
      (error) => live && setState({ data: null, error, path }),
    );
    return () => { live = false; };
  }, [path]);
  return state.path === path ? state : { data: null, error: null, path };
}

// ---------- điều hướng bằng hash: #/tab/tham-so ----------
function subscribe(cb) {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
}

export function useRoute() {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash);
  return hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
}

export const href = (...parts) => "#/" + parts.map((p) => encodeURIComponent(p)).join("/");

// ---------- định dạng số kiểu Việt Nam ----------
export const num = (x, d = 1) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d).replace(".", ","));
export const pct = (x, d = 1) => num(x * 100, d);
export const signed = (x, d = 1) => (x >= 0 ? "+" : "−") + num(Math.abs(x), d);
export const int = (x) => Math.round(x).toLocaleString("vi-VN");

// ---------- thống kê ----------
export const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);

/** KTC 95% (bootstrap ghép cặp theo câu) của trung bình a − b. */
export function bootstrapDiff(a, b, draws = 2000) {
  let seed = 12345;
  const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const m = a.length;
  if (!m) return [0, 0];
  const d = a.map((v, i) => v - b[i]);
  const out = new Float64Array(draws);
  for (let k = 0; k < draws; k++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += d[Math.floor(rand() * m)];
    out[k] = s / m;
  }
  out.sort();
  return [out[Math.floor(draws * 0.025)], out[Math.floor(draws * 0.975)]];
}

// ---------- gom đáp án ----------
/** items: [{a: mã đáp án (-1 nếu không có), s: điểm PRM}] → các nhóm theo đáp án, theo thứ tự xuất hiện. */
export function groupAnswers(items, answers) {
  const m = new Map();
  items.forEach((it, idx) => {
    if (it.a < 0) return;
    const g = m.get(it.a) || { a: it.a, count: 0, sum: 0, sq: 0, max: -1, idx: [] };
    g.count += 1; g.sum += it.s; g.sq += it.s * it.s; g.max = Math.max(g.max, it.s); g.idx.push(idx);
    m.set(it.a, g);
  });
  return [...m.values()].map((g) => ({ ...g, ok: answers[g.a].ok, show: answers[g.a].show }));
}

/** Nhóm có giá trị lớn nhất; hoà thì lấy nhóm xuất hiện trước (giống script Python). */
export function winner(groups, key) {
  let best = null;
  for (const g of groups) if (!best || g[key] > best[key]) best = g;
  return best;
}

export const LEVEL_NAMES = ["", "Mức 1", "Mức 2", "Mức 3", "Mức 4", "Mức 5"];
export const BIN_NAMES = ["", "Nhóm 1 (dễ nhất)", "Nhóm 2", "Nhóm 3", "Nhóm 4", "Nhóm 5 (khó nhất)"];

// màu theo thứ tự cố định của bảng màu tham chiếu (dataviz): mỗi phương pháp giữ một màu ở mọi biểu đồ
export const SERIES = {
  bon: { label: "Best-of-N có trọng số", color: "#257de0" },
  beam: { label: "Beam search", color: "#f47230" },
  maj: { label: "Majority voting", color: "#00b894" },
  look: { label: "Lookahead k = 3", color: "#f2a600" },
};
