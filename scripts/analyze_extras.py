"""Các phân tích bổ sung trên đủ 500 câu (chỉ CPU, vài phút). Ghi results/full500/extras_*.csv.

    python scripts/analyze_extras.py

1. Chia độ khó không dính nhau: nhóm chia bằng 32 mẫu đầu, Best-of-N đo bằng 32 mẫu sau.
2. Hiệu chỉnh PRM: điểm bước cuối so với tỉ lệ đúng thực tế.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttc import experiment as E  # noqa: E402
from ttc.full500 import load_samples, old_and_new, read_jsonl  # noqa: E402
from ttc.grading import grade  # noqa: E402

OUT = ROOT / "results" / "full500"
DATA = OUT / "data"
BEAMS = {4: 2, 16: 4, 64: 8}
LEVELS = (4, 16, 64)
Q = np.arange(500)
GRID = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01]


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"-> {name}")
    for r in rows:
        print("  ", *r, sep=" | ")


def pct(x):
    return round(float(np.mean(x)) * 100, 1)


def diff(a, b):
    mean, lo, hi = E.bootstrap(a - b)
    return f"{mean * 100:+.1f} [{lo * 100:+.1f}; {hi * 100:+.1f}]"


def vote(items, how="sum"):
    votes, right = {}, {}
    for (key, ok), score in items:
        if key is None:
            continue
        v = score * score if how == "sq" else score
        votes[key] = max(votes.get(key, 0.0), v) if how == "max" else votes.get(key, 0.0) + v
        right[key] = ok
    return float(right[max(votes, key=votes.get)]) if votes else 0.0


def sampled(correct, answers, score, n, rule, draws=200):
    """Độ chính xác kỳ vọng từng câu khi lấy ngẫu nhiên n lời giải trong các cột đã đưa vào."""
    rng = np.random.default_rng(0)
    width, acc = correct.shape[1], np.zeros(len(correct))
    rows = np.arange(len(correct))
    for _ in range(draws):
        idx = rng.permuted(np.tile(np.arange(width), (len(correct), 1)), axis=1)[:, :n]
        a, c, p = (np.take_along_axis(x, idx, 1) for x in (answers, correct, score))
        same = a[:, :, None] == a[:, None, :]
        value = same.sum(2) if rule == "majority" else (same * p[:, None, :]).sum(2)
        acc += c[rows, np.where(a >= 0, value, -1).argmax(1)]
    return acc / draws


def main():
    questions, correct, answers, prm, tokens = load_samples(DATA)
    gold = [q["answer"] for q in questions]
    old, new = old_and_new(ROOT)
    runs = {n: read_jsonl(DATA / f"beam_N{n}_M{m}.jsonl.gz") for n, m in BEAMS.items()}
    finals = {(n, i): [(grade(f["text"], gold[i]), f["score"]) for f in runs[n][i]["finals"]] for n in LEVELS for i in Q}
    beam = {n: np.array([vote(finals[n, i]) for i in Q]) for n in LEVELS}
    last = prm  # (500, 64): điểm PRM bước cuối

    # ---------- 1. chia độ khó không dính nhau ----------
    first, second = slice(0, 32), slice(32, 64)
    order = np.argsort(-correct[:, first].mean(1), kind="stable")
    bins = np.empty(500, int)
    for k, part in enumerate(np.array_split(order, 5)):
        bins[part] = k
    rows = []
    for n in (4, 16):
        bon = sampled(correct[:, second], answers[:, second], last[:, second], n, "weighted")
        for name, v in ((f"Best-of-N N={n} (32 mẫu sau)", bon), (f"Beam N={n}", beam[n])):
            rows.append([name] + [pct(v[bins == k]) for k in range(5)] + [pct(v)])
    rows.append(["số câu mỗi nhóm"] + [int((bins == k).sum()) for k in range(5)] + [500])
    print("\n[1] nhóm chia bằng 32 mẫu đầu, đo trên 32 mẫu sau (Beam không dùng các mẫu này)")
    write("extras_independent_bins.csv", ["phương pháp", "nhóm 1", "nhóm 2", "nhóm 3", "nhóm 4", "nhóm 5", "tất cả"], rows)

    # ---------- 2. hiệu chỉnh PRM ----------
    levels = np.array([q["level"] for q in questions])
    edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(last, edges) - 1, 0, 9)
    rows, ece = [], {}
    for b in range(10):
        m = which == b
        if m.any():
            rows.append([f"{edges[b]:.1f}-{edges[b + 1]:.1f}", int(m.sum()), round(float(last[m].mean()), 3), round(float(correct[m].mean()), 3)])
    for name, m_q in [("tất cả", np.ones(500, bool))] + [(f"level {l}", levels == l) for l in range(1, 6)]:
        total = 0.0
        for b in range(10):
            m = (which == b) & m_q[:, None]
            if m.any():
                total += m.sum() * abs(last[m].mean() - correct[m].mean())
        ece[name] = total / (m_q.sum() * 64)
    rows += [[f"ECE {k}", "", "", round(v, 3)] for k, v in ece.items()]
    print("\n[2] hiệu chỉnh PRM (điểm bước cuối so với tỉ lệ đúng)")
    write("extras_prm_calibration.csv", ["khoảng điểm", "số lời giải", "điểm trung bình", "tỉ lệ đúng"], rows)


if __name__ == "__main__":
    main()
