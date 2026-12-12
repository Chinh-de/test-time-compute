"""Dựng lại số liệu và hình trên đủ 500 câu MATH-500 (chỉ cần CPU, khoảng 5-10 phút).

    python scripts/analyze_full500.py

Đọc results/full500/data, ghi bảng .csv và hình .png vào results/full500.
Nhóm "200 câu cũ" là bộ dùng khi nghĩ ra phương pháp; "300 câu mới" chỉ dùng để kiểm chứng.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttc import cascade as C  # noqa: E402
from ttc import experiment as E  # noqa: E402
from ttc.full500 import load_samples, old_and_new, read_jsonl  # noqa: E402
from ttc.grading import grade  # noqa: E402

OUT = ROOT / "results" / "full500"
DATA = OUT / "data"
NS = (1, 2, 4, 8, 16, 32, 64)
BEAMS = {4: 2, 16: 4, 64: 8}          # N: M
LEVELS = (4, 16, 64)
Q = np.arange(500)
PARAMS = {"0.5B": 0.494, "1.5B": 1.54, "3B": 3.09, "7B": 7.62}      # tỉ tham số
GRID = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01]


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pct(x):
    return round(float(np.mean(x)) * 100, 1)


def interval(diff):
    mean, lo, hi = E.bootstrap(diff)
    return [round(float(v) * 100, 1) for v in (mean, lo, hi)]


def vote(finals, how="sum"):
    """Đáp án chọn theo điểm PRM trên các lời giải cuối: tổng, tổng bình phương hoặc điểm cao nhất."""
    votes, right = {}, {}
    for (key, ok), score in finals:
        if key is None:
            continue
        value = score * score if how == "sq" else score
        votes[key] = max(votes.get(key, 0.0), value) if how == "max" else votes.get(key, 0.0) + value
        right[key] = ok
    return float(right[max(votes, key=votes.get)]) if votes else 0.0


def sampled(correct, answers, score, n, rule, draws=300):
    """Độ chính xác kỳ vọng từng câu khi lấy ngẫu nhiên n trong 64 lời giải."""
    rng = np.random.default_rng(0)
    acc = np.zeros(500)
    for _ in range(draws):
        idx = rng.permuted(np.tile(np.arange(64), (500, 1)), axis=1)[:, :n]
        a, c, p = (np.take_along_axis(x, idx, 1) for x in (answers, correct, score))
        same = a[:, :, None] == a[:, None, :]
        value = same.sum(2) if rule == "majority" else (same * p[:, None, :]).sum(2)
        acc += c[Q, np.where(a >= 0, value, -1).argmax(1)]
    return acc / draws


def main():
    questions, correct, answers, prm, tokens = load_samples(DATA)
    assert len(questions) == 500
    gold = [q["answer"] for q in questions]
    old, new = old_and_new(ROOT)

    # ---------- Best-of-N, majority, beam ----------
    majority = {n: sampled(correct, answers, prm, n, "majority") for n in NS}
    bon = {n: sampled(correct, answers, prm, n, "weighted") for n in NS}
    runs = {n: read_jsonl(DATA / f"beam_N{n}_M{m}.jsonl.gz") for n, m in BEAMS.items()}
    finals = {(n, i): [(grade(f["text"], gold[i]), f["score"]) for f in runs[n][i]["finals"]]
              for n in LEVELS for i in Q}
    beam = {n: np.array([vote(finals[n, i]) for i in Q]) for n in LEVELS}
    cost = np.array([[runs[n][i]["tokens"] for i in Q] for n in LEVELS], float)

    rows = []
    for name, table in (("majority", majority), ("best-of-n", bon), ("beam", beam)):
        for n, acc in table.items():
            rows.append([name, n, pct(acc), pct(acc[old]), pct(acc[new])])
    write("accuracy.csv", ["method", "N", "all_500", "old_200", "new_300"], rows)

    plt.figure(figsize=(7, 4.5))
    for label, table in (("Majority", majority), ("PRM Best-of-N", bon), ("Beam M=√N", beam)):
        plt.plot(list(table), [pct(v) for v in table.values()], marker="o", label=label)
    plt.xscale("log", base=2)
    plt.xticks(NS, NS)
    plt.xlabel("Số lời giải N")
    plt.ylabel("Độ chính xác (%)")
    plt.title("MATH-500: tìm kiếm với PRM (500 câu)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_search.png", dpi=150)
    plt.close()

    # ---------- compute-optimal theo độ khó ----------
    bins = np.empty(500, int)
    for k, part in enumerate(np.array_split(np.argsort(-correct.mean(1), kind="stable"), 5)):
        bins[part] = k                                      # nhóm 1 dễ nhất
    methods = {**{(n, "bon"): bon[n] for n in NS}, **{(n, "beam"): beam[n] for n in LEVELS}}

    def optimal(budget):
        cand = [v for (n, _), v in methods.items() if n <= budget]
        out = np.zeros((20, 500))
        for seed in range(20):
            half = np.random.default_rng(seed).random(500) < 0.5
            for k in range(5):
                for fit, test in ((half, ~half), (~half, half)):
                    best = max(cand, key=lambda v: v[fit & (bins == k)].mean())
                    sel = test & (bins == k)
                    out[seed, sel] = best[sel]
        return out.mean(0)

    best = {n: optimal(n) for n in NS}
    rows = [[n, name] + [pct(v[bins == k]) for k in range(5)] + [pct(v)]
            for n in LEVELS for name, v in (("best-of-n", bon[n]), ("beam", beam[n]), ("compute-optimal", best[n]))]
    write("by_difficulty.csv", ["N", "method", "bin1", "bin2", "bin3", "bin4", "bin5", "all"], rows)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    left.plot(NS, [pct(bon[n]) for n in NS], marker="o", label="PRM Best-of-N")
    left.plot(NS, [pct(best[n]) for n in NS], marker="s", label="Compute-optimal")
    left.set_xscale("log", base=2)
    left.set_xticks(NS, NS)
    left.set_title("Chọn phương pháp theo độ khó")
    left.set_xlabel("Ngân sách N")
    left.set_ylabel("Độ chính xác (%)")
    left.legend()
    left.grid(alpha=0.3)
    x = np.arange(1, 6)
    for offset, (label, v) in zip((-0.2, 0.2), (("Best-of-N N=64", bon[64]), ("Beam N=64", beam[64]))):
        right.bar(x + offset, [pct(v[bins == k]) for k in range(5)], 0.4, label=label)
    right.set_title("Theo nhóm độ khó (1 dễ nhất)")
    right.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_difficulty.png", dpi=150)
    plt.close(fig)

    # ---------- đổi pretraining lấy test-time compute ----------
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, size in zip(axes, ("1.5B", "3B", "7B")):
        out = read_jsonl(DATA / f"greedy_Qwen2.5-{size}.jsonl.gz")
        greedy = np.array([grade(out[i]["text"], gold[i])[1] for i in Q], float)
        m = PARAMS[size] / PARAMS["0.5B"]
        for k, ratio in enumerate((22, 0.79, 0.16)):
            equal = m + 3 * (m - 1) / ratio                 # số lời giải 0.5B cùng FLOPs
            used = max(n for n in NS if n <= equal)
            d, lo, hi = interval(best[used] - greedy)
            rows.append([size, round(m, 1), ratio, round(equal, 1), used, pct(best[used]), pct(greedy), d, lo, hi]
                        + [round(float((best[used] - greedy)[bins == b].mean()) * 100, 1) for b in range(5)])
            ax.errorbar(k, d, yerr=[[d - lo], [hi - d]], fmt="o", capsize=4, color="#2a78d6")
        ax.axhline(0, color="#666", lw=1)
        ax.set_xticks([0, 1, 2], ["R=22", "R=0.79", "R=0.16"])
        ax.set_title(f"Qwen2.5-{size} greedy")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test-time − greedy (điểm %)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pretrain_vs_testtime.png", dpi=150)
    plt.close(fig)
    write("pretrain_vs_testtime.csv", ["model", "M", "R", "N_equal", "N_used", "test_time", "greedy", "diff",
                                       "ci_low", "ci_high", "bin1", "bin2", "bin3", "bin4", "bin5"], rows)

    # ---------- cải tiến trên beam: cascade và gộp cây ----------
    count = np.array([[n] * 500 for n in LEVELS], float)
    # câu không rút được đáp án nào thì độ tin cậy 0 (để cascade tăng cấp)
    conf = np.array([[max((s for _, s in finals[n, i]), default=0.0)
                      if any(key is not None for (key, _), _ in finals[n, i]) else 0.0 for i in Q] for n in LEVELS])
    single = np.array([beam[n] for n in LEVELS])
    pooled = np.array([[vote(sum((finals[m, i] for m in LEVELS[:k + 1]), []), "sq") for i in Q]
                       for k in range(3)])
    rows = []

    def record(name, scope, acc, ref, n_mean, token_mean):
        rows.append([name, scope, pct(acc), pct(ref), *interval(acc - ref), round(float(n_mean), 1),
                     round(float(token_mean))])

    for name, table in (("cascade", single), ("cascade, pooled PRM^2", pooled)):
        # ngưỡng chọn trên 200 câu cũ, đo trên 300 câu mới
        cand = []
        for t in GRID:
            ok, n, _ = C.cascade(table[:, old], conf[:, old], count[:, old], t)
            if n.mean() <= 64:
                cand.append((ok.mean(), -n.mean(), t))
        t = max(cand)[2]
        ok, n, _ = C.cascade(table[:, new], conf[:, new], count[:, new], t)
        _, tok, _ = C.cascade(table[:, new], conf[:, new], cost[:, new], t)
        record(f"{name} (t={t})", "new_300", ok, beam[64][new], n.mean(), tok.mean())
        # học chéo hai nửa trên cả 500 câu
        accs, ns, toks = [], [], []
        for seed in range(40):
            r = C.cross_fit(table, conf, count, GRID, 64, E.split_halves(500, seed))
            accs.append(r["adaptive"])
            ns.append(r["cost"].mean())
            toks.append(np.cumsum(cost, 0)[r["level"], Q].mean())
        record(name, "all_500_crossfit", np.mean(accs, 0), beam[64], np.mean(ns), np.mean(toks))
    for scope, ids in (("new_300", new), ("all_500_crossfit", Q)):
        record("beam N=64", scope, beam[64][ids], beam[64][ids], 64, cost[2, ids].mean())
    write("beam_improvements.csv", ["method", "questions", "accuracy", "beam64", "diff", "ci_low", "ci_high",
                                    "mean_N", "mean_tokens"], rows)

    # ---------- phân bổ thích ứng trên Best-of-N ----------
    plays = list(E.replays(correct, answers, prm, tokens, repeats=100))
    folds = E.split_halves(500, 0)
    results = {"threshold on best PRM": E.run_signal(plays, "best", (8, 12, 16, 24, 32), folds=folds),
               "predicted gain": E.run_gain(plays, (8, 12, 16, 24, 32), folds=folds)}
    rows = [[name, b, *interval(res[b]["adaptive"] - res[b]["uniform_same_tokens"])]
            for name, res in results.items() for b in res]
    write("adaptive.csv", ["method", "budget", "diff_vs_uniform", "ci_low", "ci_high"], rows)

    for name in ("accuracy.csv", "pretrain_vs_testtime.csv", "beam_improvements.csv", "adaptive.csv"):
        print(f"\n== {name}\n{(OUT / name).read_text('utf-8')}")


if __name__ == "__main__":
    main()
