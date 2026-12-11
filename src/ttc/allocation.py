"""Hai cách chia ngân sách sinh cho các câu hỏi: chia đều và thích ứng.

Mỗi "lượt phát lại" xáo thứ tự lời giải của một câu, rồi lấy dần từ đầu.
Theo Zuo & Zhu (2025), Algorithm 1: câu nào đủ tin cậy thì dừng, phần ngân sách
còn lại chia tiếp cho các câu chưa dừng. Tín hiệu dừng KHÔNG dùng đáp án đúng.
"""
import numpy as np

from .gain import state_features


def replay(correct, answers, prm, tokens):
    """Với một thứ tự lấy mẫu, tính cho mọi tiền tố n = 1..S của từng câu.

    Đáp án được chọn theo PRM weighted (cộng điểm PRM theo đáp án).
    Trả về dict các mảng (số câu, S):
      ok     đáp án chọn ở tiền tố n có đúng không
      share  tỉ phần điểm của đáp án dẫn đầu
      best   điểm PRM cao nhất đã thấy
      tokens tổng token đã sinh
      state  đặc trưng sau mỗi đợt 4 lời giải (xem gain.state_features)
    """
    n_questions, n_samples = correct.shape
    ok = np.zeros((n_questions, n_samples), bool)
    share = np.zeros((n_questions, n_samples))
    for i in range(n_questions):
        votes, leader, total = {}, -1, 0.0
        right = {}
        for n in range(n_samples):
            a = answers[i, n]
            if a >= 0:
                votes[a] = votes.get(a, 0.0) + prm[i, n]
                right[a] = correct[i, n]
                total += prm[i, n]
                if leader < 0 or votes[a] > votes[leader]:
                    leader = a
            if leader >= 0:
                ok[i, n] = right[leader]
                share[i, n] = votes[leader] / total if total > 0 else 0.0
    return {
        "ok": ok,
        "share": share,
        "best": np.maximum.accumulate(prm * (answers >= 0), axis=1),
        "tokens": np.cumsum(tokens, axis=1),
        "state": state_features(answers, prm, tokens),
    }


def stop_times(signal, threshold, step=4):
    """Số mẫu tại đó mỗi câu dừng: bội đầu tiên của `step` có signal >= threshold."""
    n_samples = signal.shape[1]
    checkpoints = np.arange(step, n_samples + 1, step)
    passed = signal[:, checkpoints - 1] >= threshold
    return np.where(passed.any(1), checkpoints[passed.argmax(1)], n_samples)


def share_budget(limits, total, rng):
    """Chia `total` lượt sinh theo kiểu xoay vòng, câu i nhận tối đa limits[i].

    Mỗi câu được ít nhất 1 lượt. Kết quả có tổng bằng min(total, limits.sum()).
    """
    total = min(int(total), int(limits.sum()))
    low, high = 1, int(limits.max())
    while low < high:  # mức L lớn nhất mà sum(min(limits, L)) vẫn <= total
        mid = (low + high + 1) // 2
        if np.minimum(limits, mid).sum() <= total:
            low = mid
        else:
            high = mid - 1
    given = np.minimum(limits, low)
    spare = total - given.sum()
    if spare > 0:
        open_questions = np.flatnonzero(limits > low)
        given[rng.choice(open_questions, spare, replace=False)] += 1
    return given


def take(table, n):
    """table[i, n[i] - 1] cho mọi câu i."""
    return table[np.arange(len(n)), n - 1]
