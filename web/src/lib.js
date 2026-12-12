import { useEffect, useState } from "react";

export function useJson(name) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    fetch(`./data/${name}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${name}: ${r.status}`))))
      .then(setData)
      .catch(setError);
  }, [name]);
  return { data, error };
}

export const pct = (x, d = 1) => (x * 100).toFixed(d);
export const signed = (x, d = 1) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);

/** Chạy cascade với một ngưỡng; trả về độ chính xác, số lời giải và token trung bình trên các câu `ids`. */
export function runCascade(c, ids, threshold, pooled) {
  const table = pooled ? c.pooled : c.single;
  const last = c.levels.length - 1;
  let ok = 0, n = 0, tok = 0;
  const hit = new Array(ids.length);
  ids.forEach((q, idx) => {
    let stop = last;
    for (let k = 0; k < last; k++) {
      if (c.conf[q][k] >= threshold) { stop = k; break; }
    }
    let t = 0, count = 0;
    for (let k = 0; k <= stop; k++) { t += c.tokens[q][k]; count += c.levels[k]; }
    hit[idx] = table[q][stop];
    ok += hit[idx]; n += count; tok += t;
  });
  const m = ids.length;
  return { acc: ok / m, n: n / m, tokens: tok / m, hit };
}

export function fixedLevel(c, ids, k, pooled) {
  const table = c.single;
  const hit = ids.map((q) => table[q][k]);
  const tokens = ids.reduce((s, q) => s + c.tokens[q][k], 0) / ids.length;
  return { acc: hit.reduce((a, b) => a + b, 0) / ids.length, tokens, n: c.levels[k], hit };
}

/** Khoảng tin cậy 95% (bootstrap theo cặp) của chênh lệch độ chính xác. */
export function bootstrapDiff(a, b, draws = 1000) {
  let seed = 12345;
  const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
  const m = a.length, diffs = [];
  for (let d = 0; d < draws; d++) {
    let s = 0;
    for (let i = 0; i < m; i++) { const j = Math.floor(rand() * m); s += a[j] - b[j]; }
    diffs.push(s / m);
  }
  diffs.sort((x, y) => x - y);
  return [diffs[Math.floor(draws * 0.025)], diffs[Math.floor(draws * 0.975)]];
}
