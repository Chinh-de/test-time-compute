"""Phân tích lookahead k=3 trên 500 câu. Gộp nhiều file kết quả theo chỉ số câu `i`
(ví dụ hai phiên chạy song song, phiên sau làm các câu cuối), rồi so với beam cùng chi phí.

Chạy từ thư mục gốc:
    python scripts/analyze_lookahead.py 4  results/full500/data/lookahead_N4_M2_k3.jsonl.gz
    python scripts/analyze_lookahead.py 16 results/full500/data/lookahead_N16_M4_k3_part1.jsonl.gz \\
                                           results/full500/data/lookahead_N16_M4_k3_part2.jsonl.gz
Tham số đầu là N của lookahead; chi phí = N*(k+1) lời giải. Ghi thêm results/full500/lookahead_N<N>.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ttc.full500 import read_jsonl  # noqa: E402
from ttc.grading import grade  # noqa: E402

DATA = ROOT / "results" / "full500" / "data"
BEAM_FOR_COST = {4: (4, 2), 16: (16, 4), 64: (64, 8)}


def outcome(run, gold):
    acc, tok = np.full(500, np.nan), np.full(500, np.nan)
    for i, row in run.items():
        votes, right = {}, {}
        for f in row["finals"]:
            key, ok = grade(f["text"], gold[i])
            if key is not None:
                votes[key] = votes.get(key, 0.0) + f["score"]
                right[key] = ok
        acc[i] = float(right[max(votes, key=votes.get)]) if votes else 0.0
        tok[i] = row["tokens"]
    return acc, tok


def ci(diff, seed=1):
    rng = np.random.default_rng(seed)
    m = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return f"{100 * diff.mean():+.1f} [{100 * np.percentile(m, 2.5):+.1f}; {100 * np.percentile(m, 97.5):+.1f}]"


def main():
    n, files = int(sys.argv[1]), sys.argv[2:]
    gold = [json.loads(l)["answer"] for l in open(ROOT / "data" / "math500.jsonl", encoding="utf-8")]
    run = {}
    for f in files:
        run.update(read_jsonl(f))
    print(f"{len(run)}/500 câu có kết quả")
    look, tokens = outcome(run, gold)
    done = ~np.isnan(look)
    rows = [["phương pháp", "chi phí (lời giải)", "token/câu", "độ chính xác (%)", "chênh so với lookahead [95% CI]"]]
    rows.append([f"Lookahead N={n}, k=3", n * 4, round(float(tokens[done].mean())), round(100 * look[done].mean(), 1), ""])
    for beam_n in sorted({n, n * 4} & set(BEAM_FOR_COST)):
        b, m = BEAM_FOR_COST[beam_n]
        beam, btok = outcome(read_jsonl(DATA / f"beam_N{beam_n}_M{m}.jsonl.gz"), gold)
        rows.append([f"Beam N={beam_n}", beam_n, round(float(btok[done].mean())), round(100 * beam[done].mean(), 1),
                     ci((look - beam)[done])])
    for r in rows:
        print(" | ".join(str(x) for x in r))
    with open(ROOT / "results" / "full500" / f"lookahead_N{n}.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


if __name__ == "__main__":
    main()
