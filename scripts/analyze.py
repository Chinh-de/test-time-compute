"""Sinh mọi hình và bảng từ kết quả thô.

    python scripts/analyze.py --run results/full
    python scripts/analyze.py --legacy legacy/ttc-results --run results/legacy-200
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ttc import analysis as A

# Số tham số (tỉ) của các model trong thang Qwen2.5-Instruct
PARAMS = {"Qwen2.5-0.5B-Instruct": 0.494, "Qwen2.5-1.5B-Instruct": 1.54,
          "Qwen2.5-3B-Instruct": 3.09, "Qwen2.5-7B-Instruct": 7.62}
SMALL = "Qwen2.5-0.5B-Instruct"
R_VALUES = [22, 0.79, 0.16]


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def log_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, ticks)
    ax.grid(alpha=.3)
    ax.set_xlabel("Ngân sách sinh N")


def plot_lines(ax, acc, names, **style):
    for name in names:
        xs = sorted(N for (m, N) in acc if m == name)
        ax.plot(xs, [acc[(name, N)].mean() * 100 for N in xs], marker="o", label=name, **style)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="thư mục kết quả, ví dụ results/full")
    parser.add_argument("--legacy", help="thư mục pickle của notebook cũ")
    parser.add_argument("--data", default="data/math500.jsonl")
    args = parser.parse_args()

    run = A.load_legacy(args.legacy, args.data) if args.legacy else A.load_run(args.run, args.data)
    A.grade_run(run)
    figures, tables = os.path.join(args.run, "figures"), os.path.join(args.run, "tables")
    os.makedirs(figures, exist_ok=True)
    os.makedirs(tables, exist_ok=True)

    samples = run["samples"]
    P = len(samples)
    acc = A.sample_accuracy(samples, A.BUDGETS)
    acc.update(A.search_accuracy(run))
    budgets = sorted({N for (m, N) in acc if m == A.BON})
    bins = {"oracle": A.difficulty_bins(A.oracle_score(samples)),
            "predicted": A.difficulty_bins(A.predicted_score(samples))}
    print(f"{P} câu | pass@1 = {A.oracle_score(samples).mean() * 100:.1f}%")

    # Bảng 1: độ chính xác, khoảng tin cậy, chi phí token
    mean_tokens = np.mean([s["ntok"] for group in samples for s in group])
    tokens = {(m, N): mean_tokens * N for (m, N) in acc if m in (A.MAJORITY, A.BON)}
    for (lookahead, N, M), rows in run["search"].items():
        if all("gen_tokens" in r for r in rows):
            for label in A.search_labels(lookahead, N, M):
                tokens[(label, N * (lookahead + 1))] = np.mean([r["gen_tokens"] for r in rows])
    table = []
    for (m, N), values in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        lo, hi = A.bootstrap_ci(values)
        table.append({"N": N, "phuong_phap": m, "acc": round(values.mean() * 100, 1), "ci_lo": round(lo, 1),
                      "ci_hi": round(hi, 1), "token_moi_cau": round(tokens[(m, N)]) if (m, N) in tokens else None})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(tables, "accuracy.csv"), index=False)
    print(table.to_string(index=False))

    search_names = sorted({m for (m, _) in acc if m not in (A.MAJORITY, A.BON)})

    # Hình 1: các phương pháp theo ngân sách (Hình 3 trái của bài báo)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    plot_lines(ax, acc, [A.MAJORITY, A.BON])
    plot_lines(ax, acc, search_names, ls="--")
    log_axis(ax, budgets)
    ax.set_ylabel("Độ chính xác (%)")
    ax.legend(fontsize=8)
    finish(fig, os.path.join(figures, "search_methods.png"))

    # Hình 2: theo bin độ khó (Hình 3 phải)
    search_budgets = sorted({N for (m, N) in acc if m in search_names})
    if search_budgets:
        fig, axes = plt.subplots(1, len(search_budgets), figsize=(5 * len(search_budgets), 4),
                                 squeeze=False, sharey=True)
        for ax, N in zip(axes[0], search_budgets):
            names = [m for m in [A.BON] + search_names if (m, N) in acc]
            width = 0.8 / len(names)
            for k, m in enumerate(names):
                ax.bar(np.arange(1, 6) + (k - (len(names) - 1) / 2) * width,
                       [acc[(m, N)][bins["oracle"] == b].mean() * 100 for b in range(1, 6)], width, label=m)
            ax.set_title(f"N = {N}")
            ax.set_xlabel("Bin độ khó (1 dễ, 5 khó)")
            ax.legend(fontsize=7)
        axes[0][0].set_ylabel("Độ chính xác (%)")
        finish(fig, os.path.join(figures, "by_difficulty.png"))

    # Hình 3: compute-optimal (Hình 4)
    optimal = {kind: {N: A.compute_optimal(acc, b, N) for N in budgets} for kind, b in bins.items()}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    plot_lines(ax, acc, [A.MAJORITY, A.BON])
    for kind, per_n in optimal.items():
        ax.plot(budgets, [per_n[N].mean() * 100 for N in budgets], marker="s", lw=2,
                label=f"Compute-optimal ({kind})")
    log_axis(ax, budgets)
    ax.set_ylabel("Độ chính xác (%)")
    ax.legend(fontsize=8)
    finish(fig, os.path.join(figures, "compute_optimal.png"))
    pd.DataFrame({"N": budgets, "bon": [acc[(A.BON, N)].mean() * 100 for N in budgets],
                  **{k: [v[N].mean() * 100 for N in budgets] for k, v in optimal.items()}}
                 ).round(1).to_csv(os.path.join(tables, "compute_optimal.csv"), index=False)

    # Hình 4: so FLOPs với model lớn (Hình 9)
    greedy = {name: np.array([float(A.grade(r["text"], p["answer"])[1])
                              for p, r in zip(run["problems"], rows)]) for name, rows in run["greedy"].items()}
    bigger = [m for m in PARAMS if m in greedy and m != SMALL]
    if not bigger:
        print("Chưa có kết quả greedy: bỏ qua phần so FLOPs")
        return
    rows = []
    for model in bigger:
        M = PARAMS[model] / PARAMS[SMALL]
        for R in R_VALUES:
            n_eq = A.n_equivalent(M, R)
            used = max(N for N in budgets if N <= n_eq)  # không vượt ngân sách đã đo
            for group in ["all", 1, 2, 3, 4, 5]:
                mask = np.ones(P, bool) if group == "all" else bins["oracle"] == group
                diff = optimal["oracle"][used][mask] - greedy[model][mask]
                lo, hi = A.bootstrap_ci(diff)
                rows.append({"model": model, "M": round(M, 1), "R": R, "N_eq": round(n_eq, 1), "N_dung": used,
                             "nhom": group, "test_time": round(optimal["oracle"][used][mask].mean() * 100, 1),
                             "greedy": round(greedy[model][mask].mean() * 100, 1),
                             "chenh": round(diff.mean() * 100, 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1)})
    flops = pd.DataFrame(rows)
    flops.to_csv(os.path.join(tables, "flops.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model in bigger:
        part = flops[(flops.model == model) & (flops.nhom == "all")]
        ax.errorbar(range(len(part)), part.chenh, yerr=[part.chenh - part.ci_lo, part.ci_hi - part.chenh],
                    marker="o", capsize=3, label=model)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(R_VALUES)), [f"R = {R}" for R in R_VALUES])
    ax.set_ylabel("0.5B + search trừ model lớn greedy (điểm %)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    finish(fig, os.path.join(figures, "flops.png"))


if __name__ == "__main__":
    main()
