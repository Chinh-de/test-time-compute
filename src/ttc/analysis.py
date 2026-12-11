"""Best-of-N, chia bin độ khó, compute-optimal, quy đổi FLOPs. Chỉ cần CPU."""
import glob
import os
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .grading import grade
from .store import load_problems, read_rows

BUDGETS = [1, 2, 4, 8, 16, 32, 64]
MAJORITY, BON = "Majority", "PRM Best-of-N weighted"


# ---------- Nạp dữ liệu ----------

def load_run(run_dir, data_path):
    """Nạp results/<run>/raw. Trả về dict gồm problems, samples, search, greedy."""
    raw = os.path.join(run_dir, "raw")
    problems = load_problems(data_path)
    samples_rows = read_rows(os.path.join(raw, "samples.jsonl.gz"))
    prm_rows = read_rows(os.path.join(raw, "prm.jsonl.gz"))
    ids = sorted(set(samples_rows) & set(prm_rows))
    if not ids:
        raise SystemExit(f"Chưa có mẫu đã chấm PRM trong {raw}")
    samples = [[dict(s, prm=p[-1]) for s, p in zip(samples_rows[i]["samples"], prm_rows[i]["steps"])]
               for i in ids]

    search, greedy = {}, {}
    for path in sorted(glob.glob(os.path.join(raw, "*.jsonl.gz"))):
        name = os.path.basename(path)[:-len(".jsonl.gz")]
        rows = read_rows(path)
        if not set(ids) <= set(rows):
            if name not in ("samples", "prm"):
                print(f"Bỏ qua {name}: mới có {len(set(ids) & set(rows))}/{len(ids)} câu")
            continue
        m = re.fullmatch(r"(beam|look(\d+))_(\d+)_(\d+)", name)
        if m:
            search[(int(m[2] or 0), int(m[3]), int(m[4]))] = [rows[i] for i in ids]
        elif name.startswith("greedy_"):
            greedy[name[len("greedy_"):]] = [rows[i] for i in ids]
    return {"problems": [problems[i] for i in ids], "samples": samples, "search": search, "greedy": greedy}


def load_legacy(legacy_dir, data_path, per_level=40, seed=0):
    """Nạp kết quả 200 câu của notebook cũ, để đối chiếu mã mới với số cũ."""
    def load(name):
        with open(os.path.join(legacy_dir, name), "rb") as f:
            return pickle.load(f)

    df = pd.DataFrame(load_problems(data_path))
    chosen = pd.concat([g.sample(n=min(per_level, len(g)), random_state=seed) for _, g in df.groupby("level")])
    raw, prm = load("samples.pkl"), load("prm_full.pkl")
    samples = [[dict(s, prm=p[-1]) for s, p in zip(raw[i], prm[i])] for i in range(len(raw))]
    search = {}
    for path in glob.glob(os.path.join(legacy_dir, "beam_N*_M*.pkl")):
        N, M = map(int, re.findall(r"\d+", os.path.basename(path)))
        res = load(os.path.basename(path))
        # Bản cũ chỉ lưu lời giải được chọn và không đếm token
        search[(0, N, M)] = [{"finals": [{"text": res[i]["text"], "score": res[i]["last"] or 0.0}],
                              "n_final": res[i]["n_final"]} for i in range(len(raw))]
    return {"problems": chosen.to_dict("records"), "samples": samples, "search": search, "greedy": {}}


def grade_run(run):
    """Thêm key/correct vào mọi mẫu."""
    for problem, group in zip(run["problems"], run["samples"]):
        for s in group:
            s["key"], s["correct"] = grade(s["text"], problem["answer"])
    return run


# ---------- Chọn đáp án ----------

def majority(items):
    votes = Counter(s["key"] for s in items if s["key"] is not None)
    return votes.most_common(1)[0][0] if votes else None


def weighted(items):
    """Best-of-N weighted: cộng điểm PRM bước cuối của các lời giải cùng đáp án."""
    total = defaultdict(float)
    for s in items:
        if s["key"] is not None:
            total[s["key"]] += s["prm"]
    return max(total, key=total.get) if total else None


def sample_accuracy(samples, budgets, resamples=16, seed=0):
    """{(phương pháp, N): mảng độ chính xác từng câu}, lấy trung bình trên các tập con ngẫu nhiên."""
    n_samples = len(samples[0])
    budgets = [N for N in budgets if N <= n_samples]
    rng = np.random.default_rng(seed)
    subsets = {N: [[np.arange(n_samples)] if N >= n_samples
                   else [rng.choice(n_samples, N, replace=False) for _ in range(resamples)]
                   for _ in samples] for N in budgets}
    acc = {}
    for name, select in ((MAJORITY, majority), (BON, weighted)):
        for N in budgets:
            per_question = []
            for group, idx_list in zip(samples, subsets[N]):
                hits = []
                for idx in idx_list:
                    chosen = [group[j] for j in idx]
                    key = select(chosen)
                    hits.append(any(s["key"] == key and s["correct"] for s in chosen) if key else False)
                per_question.append(np.mean(hits))
            acc[(name, N)] = np.array(per_question)
    return acc


def search_labels(lookahead, N, M):
    """Một cấu hình có thể thuộc nhiều đường, ví dụ (16, 4) vừa là M=4 vừa là M=√N."""
    kind = f"Lookahead-{lookahead}" if lookahead else "Beam"
    labels = []
    if M == 4:
        labels.append(f"{kind} (M=4)")
    if M * M == N:
        labels.append(f"{kind} (M=√N)")
    return labels or [f"{kind} (M={M})"]


def search_accuracy(run):
    """Độ chính xác của search. Khoá là (nhãn, chi phí); lookahead k tốn N*(k+1) như bài báo."""
    acc = {}
    for (lookahead, N, M), rows in run["search"].items():
        per_question = []
        for problem, row in zip(run["problems"], rows):
            finals = []
            for c in row["finals"]:
                key, ok = grade(c["text"], problem["answer"])
                finals.append({"key": key, "correct": ok, "prm": c["score"]})
            key = weighted(finals)
            per_question.append(float(any(c["key"] == key and c["correct"] for c in finals) if key else False))
        for label in search_labels(lookahead, N, M):
            acc[(label, N * (lookahead + 1))] = np.array(per_question)
    return acc


# ---------- Độ khó và compute-optimal ----------

def difficulty_bins(score, n_bins=5):
    """score lớn = dễ = bin nhỏ. Bin 1 dễ nhất."""
    rank = pd.Series(-np.asarray(score, dtype=float)).rank(method="first")
    return pd.qcut(rank, n_bins, labels=range(1, n_bins + 1)).astype(int).values


def oracle_score(samples):
    return np.array([np.mean([s["correct"] for s in group]) for group in samples])


def predicted_score(samples):
    return np.array([np.mean([s["prm"] for s in group]) for group in samples])


def compute_optimal(acc, bins, N, reps=50, seed=0):
    """Độ chính xác từng câu khi mỗi bin chọn chiến lược tốt nhất có chi phí <= N.

    Chọn bằng 2-fold cross-validation trong từng bin, lặp `reps` lần. Không tính Majority
    vì nó không dùng PRM.
    """
    candidates = sorted(k for k in acc if k[0] != MAJORITY and k[1] <= N)
    A = np.stack([acc[k] for k in candidates])
    rng = np.random.default_rng(seed)
    total = np.zeros(A.shape[1])
    for _ in range(reps):
        for b in np.unique(bins):
            idx = rng.permutation(np.where(bins == b)[0])
            folds = [idx[:len(idx) // 2], idx[len(idx) // 2:]]
            for f in (0, 1):
                train, test = folds[1 - f], folds[f]
                best = int(A[:, train].mean(1).argmax()) if len(train) else 0
                total[test] += A[best, test]
    return total / reps


# ---------- FLOPs và thống kê ----------

def n_equivalent(M, R):
    """Số lời giải model nhỏ được sinh để tốn FLOPs bằng model lớn hơn M lần chạy greedy."""
    return M + 3 * (M - 1) / R


def bootstrap_ci(values, reps=2000, seed=1):
    """Khoảng tin cậy 95% của trung bình (đơn vị: %)."""
    values = np.asarray(values, dtype=float)
    means = np.random.default_rng(seed).choice(values, (reps, len(values))).mean(1) * 100
    return tuple(np.percentile(means, [2.5, 97.5]))
