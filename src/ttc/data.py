"""Nạp 200 câu MATH-500 và 64 lời giải mỗi câu do notebook Mục 5 sinh ra."""
import io
import json
import pickle
from pathlib import Path

import numpy as np

from .grading import grade


class _NoCodeUnpickler(pickle.Unpickler):
    """Chỉ cho đọc dữ liệu thuần (dict, list, str, số): chặn pickle chạy mã."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"pickle đòi nạp {module}.{name}, từ chối")


def safe_loads(raw):
    return _NoCodeUnpickler(io.BytesIO(raw)).load()


def select_questions(rows, per_level=40, seed=0):
    """Lấy đúng 200 câu, đúng thứ tự như notebook sinh mẫu (cần pandas)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    picked = [g.sample(n=min(per_level, len(g)), random_state=seed) for _, g in df.groupby("level")]
    return pd.concat(picked).to_dict("records")


def load(root):
    """Trả về (questions, correct, answers, prm, tokens); bốn mảng cuối cỡ (số câu, số mẫu)."""
    root = Path(root)
    rows = [json.loads(line) for line in (root / "data/math500.jsonl").read_text("utf-8").splitlines()]
    questions = select_questions(rows)
    samples = safe_loads((root / "ttc-results/samples.pkl").read_bytes())
    steps = safe_loads((root / "ttc-results/prm_full.pkl").read_bytes())
    return (questions, *to_arrays(questions, samples, steps))


def to_arrays(questions, samples, steps):
    """answers: mã số của đáp án trong từng câu (-1 nếu không có đáp án)."""
    shape = (len(questions), len(samples[0]))
    correct, answers = np.zeros(shape, bool), np.full(shape, -1)
    prm, tokens = np.zeros(shape), np.zeros(shape, int)
    for i, question in enumerate(questions):
        codes = {}
        for j, sample in enumerate(samples[i]):
            key, correct[i, j] = grade(sample["text"], question["answer"])
            if key is not None:
                answers[i, j] = codes.setdefault(key, len(codes))
            prm[i, j] = steps[i][j][-1]
            tokens[i, j] = sample["ntok"]
    return correct, answers, prm, tokens
