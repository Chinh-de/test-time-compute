"""Chia ngân sách theo mức lợi dự đoán: câu nào sinh thêm đáng nhất thì được thêm trước.

Khác với dừng theo ngưỡng, câu "hết hy vọng" (sinh thêm cũng không đúng hơn) bị xếp cuối.
Mô hình dự đoán là hồi quy ridge, học trên một nửa số câu và áp dụng cho nửa còn lại.
"""
import heapq

import numpy as np


def state_features(answers, prm, tokens, step=4):
    """Trạng thái sau mỗi đợt `step` lời giải, cỡ (câu, đợt, 9). Không dùng đáp án đúng."""
    n_questions, n_samples = answers.shape
    out = np.zeros((n_questions, n_samples // step, 9))
    for i in range(n_questions):
        votes, count, best, used = {}, {}, 0.0, 0
        for j in range(n_samples):
            a, used = answers[i, j], used + tokens[i, j]
            if a >= 0:
                votes[a] = votes.get(a, 0.0) + prm[i, j]
                count[a] = count.get(a, 0) + 1
                best = max(best, prm[i, j])
            n = j + 1
            if n % step:
                continue
            first, second = (sorted(votes.values(), reverse=True) + [0.0, 0.0])[:2]
            total = sum(votes.values())
            leader = max(votes, key=votes.get) if votes else None
            out[i, n // step - 1] = (
                1.0,
                first / total if total else 0.0,          # tỉ phần của đáp án dẫn đầu
                best,                                     # PRM cao nhất
                (first - second) / n,                     # khoảng cách tới đáp án thứ hai
                votes.get(leader, 0.0) / count.get(leader, 1),  # PRM trung bình của đáp án dẫn đầu
                len(votes) / n,                           # độ đa dạng đáp án
                sum(count.values()) / n,                  # tỉ lệ lời giải có đáp án
                used / n / 500,                           # độ dài trung bình
                np.log2(n) / 6,
            )
    return out


def expand(features):
    """Thêm tích từng cặp đặc trưng (bỏ cột hằng số)."""
    i, j = np.triu_indices(features.shape[-1] - 1)
    return np.concatenate([features, features[..., 1:][..., i] * features[..., 1:][..., j]], -1)


def fit_ridge(x, y, penalty=1.0):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def predict_gains(features, ok, folds, horizon=4):
    """Dự đoán mức tăng P(đúng) nếu sinh thêm `horizon` đợt.

    features: (lượt, câu, đợt, d); ok: (lượt, câu, đợt). Nhãn đúng/sai chỉ dùng khi học,
    và mỗi nửa được dự đoán bằng mô hình học trên nửa kia.
    """
    x = expand(features)
    n_checkpoints = ok.shape[2]
    later = np.minimum(np.arange(n_checkpoints) + horizon, n_checkpoints - 1)
    target = ok[:, :, later].astype(float) - ok
    gains = np.zeros(ok.shape)
    for fold, other in (folds, folds[::-1]):
        weights = fit_ridge(x[:, other].reshape(-1, x.shape[-1]), target[:, other].reshape(-1))
        gains[:, fold] = x[:, fold] @ weights
    return gains


def greedy_allocate(gains, total, step=4, cost=None):
    """Mỗi câu nhận `step` lời giải trước; mỗi lần sau cấp `step` cho câu có mức lợi cao nhất.

    gains: (câu, đợt). cost (câu, đợt): token trung bình mỗi lời giải, nếu muốn tính lợi trên token.
    """
    n_questions, n_checkpoints = gains.shape
    done = np.ones(n_questions, int)             # số đợt đã cấp
    left = total - step * n_questions

    def priority(i):
        value = gains[i, done[i] - 1]
        if cost is not None:
            value = value / cost[i, done[i] - 1]
        return -value, i

    queue = [priority(i) for i in range(n_questions)]
    heapq.heapify(queue)
    while left >= step and queue:
        _, i = heapq.heappop(queue)
        done[i] += 1
        left -= step
        if done[i] < n_checkpoints:
            heapq.heappush(queue, priority(i))
    return done * step
