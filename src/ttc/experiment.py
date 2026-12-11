"""So sánh chia đều và thích ứng ở cùng số lượt sinh, chọn ngưỡng trên nửa còn lại."""
import numpy as np

from .allocation import replay, share_budget, stop_times, take
from .gain import greedy_allocate, predict_gains

THRESHOLDS = {"best": [0.5, 0.8, 0.9, 0.95, 0.98, 0.99],
              "share": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}


def replays(correct, answers, prm, tokens, repeats=200, seed=0):
    """`repeats` thứ tự lấy mẫu ngẫu nhiên, dùng chung cho mọi phương pháp."""
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        order = rng.random(correct.shape).argsort(axis=1)
        yield replay(*(np.take_along_axis(a, order, axis=1) for a in (correct, answers, prm, tokens)))


def uniform_curve(plays):
    """Chia đều n = 1..S: (độ chính xác từng câu, token trung bình) trung bình qua các lượt phát lại."""
    acc = sum(play["ok"].astype(float) for play in plays) / len(plays)
    tokens = sum(play["tokens"].astype(float) for play in plays) / len(plays)
    return acc, tokens.mean(0)


def at_same_tokens(curve, target):
    """Độ chính xác từng câu của chia đều khi tiêu đúng `target` token mỗi câu (nội suy tuyến tính)."""
    acc, tokens = curve
    return np.array([np.interp(target, tokens, row) for row in acc])


def split_halves(n_questions, seed=0):
    """Hai nửa ngẫu nhiên. Mỗi nửa được đánh giá bằng ngưỡng hoặc mô hình học trên nửa kia."""
    return np.array_split(np.random.default_rng(seed).permutation(n_questions), 2)


def run_signal(plays, signal, budgets, seed=0, folds=None):
    """Độ chính xác từng câu của phương pháp thích ứng và của chia đều cùng tổng lượt sinh.

    folds: hai nhóm câu (mặc định hai nửa ngẫu nhiên). Muốn kiểm chứng trên câu mới thì truyền
    (câu mới, câu cũ) và chỉ đọc kết quả ở câu mới: ngưỡng cho câu mới được chọn trên câu cũ.

    Trả về {budget: dict(adaptive, uniform, uniform_same_tokens, n, adaptive_tokens, uniform_tokens)}, mỗi giá trị cỡ (số câu,).
    """
    rng = np.random.default_rng(seed)
    n_questions, n_samples = plays[0]["ok"].shape
    if folds is None:
        folds = np.array_split(rng.permutation(n_questions), 2)
    grid = THRESHOLDS[signal]
    curve = uniform_curve(plays)
    out = {}
    for budget in budgets:
        # acc[t, i]: độ chính xác của câu i với ngưỡng thứ t, ngân sách chia trong từng nửa
        acc, used, cost = (np.zeros((len(grid), n_questions)) for _ in range(3))
        for play in plays:
            for t, threshold in enumerate(grid):
                limits = stop_times(play[signal], threshold)
                n = np.zeros(n_questions, int)
                for fold in folds:
                    n[fold] = share_budget(limits[fold], budget * len(fold), rng)
                acc[t] += take(play["ok"], n)
                used[t] += n
                cost[t] += take(play["tokens"], n)
        acc, used, cost = acc / len(plays), used / len(plays), cost / len(plays)

        chosen = np.zeros(n_questions, int)
        for fold, other in (folds, folds[::-1]):
            chosen[fold] = acc[:, other].mean(1).argmax()  # chọn ngưỡng trên nửa kia
        pick = lambda table: table[chosen, np.arange(n_questions)]

        uniform, uniform_tokens = np.zeros(n_questions), np.zeros(n_questions)
        for play in plays:
            limits = np.full(n_questions, n_samples)
            for fold in folds:
                # chia đều đúng bằng số lượt mà phương pháp thích ứng đã dùng
                total = round(pick(used)[fold].sum())
                n = share_budget(limits[fold], total, rng)
                uniform[fold] += take(play["ok"][fold], n)
                uniform_tokens[fold] += take(play["tokens"][fold], n)
        out[budget] = {"uniform_same_tokens": at_same_tokens(curve, pick(cost).mean()),
                       "adaptive": pick(acc), "uniform": uniform / len(plays), "n": pick(used),
                       "adaptive_tokens": pick(cost), "uniform_tokens": uniform_tokens / len(plays),
                       "thresholds": [grid[chosen[f[0]]] for f in folds]}
    return out


def run_gain(plays, budgets, per_token=False, step=4, seed=0, folds=None):
    """Chia theo mức lợi dự đoán. Cùng cách chia nửa (và cùng ý nghĩa của folds) với run_signal."""
    n_questions = plays[0]["ok"].shape[0]
    if folds is None:
        folds = split_halves(n_questions, seed)
    ok = np.stack([play["ok"][:, step - 1::step] for play in plays])
    gains = predict_gains(np.stack([play["state"] for play in plays]), ok, folds)
    lengths = [play["tokens"][:, step - 1::step] / np.arange(step, play["tokens"].shape[1] + 1, step)
               for play in plays] if per_token else [None] * len(plays)
    curve = uniform_curve(plays)
    out = {}
    for budget in budgets:
        acc, used, cost = np.zeros(n_questions), np.zeros(n_questions), np.zeros(n_questions)
        for play, gain, length in zip(plays, gains, lengths):
            n = np.zeros(n_questions, int)
            for fold in folds:
                n[fold] = greedy_allocate(gain[fold], budget * len(fold), step,
                                          None if length is None else length[fold])
            acc += take(play["ok"], n)
            used += n
            cost += take(play["tokens"], n)
        cost /= len(plays)
        out[budget] = {"adaptive": acc / len(plays), "n": used / len(plays), "adaptive_tokens": cost,
                       "uniform_same_tokens": at_same_tokens(curve, cost.mean())}
    return out


def bootstrap(diff, resamples=4000, seed=1):
    """Trung bình và CI 95% (bootstrap theo câu hỏi) của một hiệu từng câu."""
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(1)
    return diff.mean(), *np.percentile(means, [2.5, 97.5])


def gain_over_uniform(plays, gains, folds, budgets, step=4):
    """Hơn chia đều cùng token, từng câu, khi cấp lượt theo `gains` (mỗi lượt phát lại một mảng).

    Dùng cho các kiểm tra độ vững: đổi đặc trưng, cách chia, tầm nhìn hoặc dùng mốc biết trước.
    """
    n_questions = plays[0]["ok"].shape[0]
    curve = uniform_curve(plays)
    out = {}
    for budget in budgets:
        acc, tokens = np.zeros(n_questions), np.zeros(n_questions)
        for play, gain in zip(plays, gains):
            n = np.zeros(n_questions, int)
            for fold in folds:
                n[fold] = greedy_allocate(gain[fold], budget * len(fold), step)
            acc += take(play["ok"], n)
            tokens += take(play["tokens"], n)
        out[budget] = acc / len(plays) - at_same_tokens(curve, tokens.mean() / len(plays))
    return out


def oracle_gains(curve_acc, step=4):
    """Mốc tham chiếu: mức lợi tính từ đường cong đúng thật của từng câu (cần biết đáp án).

    curve_acc: (câu, S) accuracy khi chia đều n lời giải. Đây là heuristic tham lam, không phải cận trên chặt.
    """
    points = curve_acc[:, step - 1::step]
    gains = np.zeros(points.shape)
    for k in range(points.shape[1] - 1):
        slopes = (points[:, k + 1:] - points[:, [k]]) / np.arange(1, points.shape[1] - k)
        gains[:, k] = np.maximum(slopes.max(1), 0)
    return gains
