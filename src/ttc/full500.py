"""Nạp kết quả chạy đủ 500 câu (notebook full500-samples và full500-beam).

Tách 500 câu thành 200 câu cũ (đúng bộ nhóm đã dùng, nơi phương pháp được nghĩ ra)
và 300 câu mới (chưa từng xem): dùng câu cũ để học, câu mới để kiểm chứng.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from .data import select_questions, to_arrays
from .grading import grade


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {row["i"]: row for row in map(json.loads, f)}


def old_and_new(root):
    """Chỉ số (theo thứ tự trong MATH-500) của 200 câu cũ và các câu còn lại."""
    rows = [json.loads(line) for line in (Path(root) / "data/math500.jsonl").read_text("utf-8").splitlines()]
    position = {row["unique_id"]: i for i, row in enumerate(rows)}
    old = sorted(position[q["unique_id"]] for q in select_questions(rows))
    new = sorted(set(range(len(rows))) - set(old))
    return np.array(old), np.array(new)


def load_samples(folder):
    """(câu hỏi, correct, answers, prm, tokens) cho các câu đã có cả lời giải và điểm PRM."""
    samples, steps = read_jsonl(Path(folder) / "samples.jsonl.gz"), read_jsonl(Path(folder) / "prm.jsonl.gz")
    ids = sorted(set(samples) & set(steps))
    questions = [samples[i] for i in ids]
    arrays = to_arrays(questions, [samples[i]["samples"] for i in ids], [steps[i]["steps"] for i in ids])
    return (questions, *arrays)


def beam_outcome(row, gold):
    """Kết quả một lần beam search: đáp án chọn theo PRM weighted trên các lời giải cuối.

    Trả về (đúng, share, best, token): share là tỉ phần điểm của đáp án được chọn, best là
    điểm PRM cao nhất của lời giải cuối. Cả hai không dùng đáp án đúng.
    """
    votes, right = {}, {}
    for final in row["finals"]:
        key, ok = grade(final["text"], gold)
        if key is not None:
            votes[key] = votes.get(key, 0.0) + final["score"]
            right[key] = ok
    if not votes:
        return False, 0.0, 0.0, row["tokens"]
    leader = max(votes, key=votes.get)
    total = sum(votes.values())
    best = max(final["score"] for final in row["finals"])
    return right[leader], votes[leader] / total if total > 0 else 0.0, best, row["tokens"]


def load_beams(folder, questions, configs):
    """Mảng (cấu hình, câu) correct, share, best, tokens cho các câu có đủ mọi cấu hình."""
    runs = [read_jsonl(Path(folder) / f"beam_N{n}_M{m}.jsonl.gz") for n, m in configs]
    keep = [q for q in questions if all(q["i"] in run for run in runs)]
    out = np.array([[beam_outcome(run[q["i"]], q["answer"]) for q in keep] for run in runs], dtype=object)
    correct, share, best, tokens = (out[..., k].astype(t) for k, t in enumerate((bool, float, float, float)))
    return [q["i"] for q in keep], correct, share, best, tokens
