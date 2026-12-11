"""Beam search tăng cấp thích ứng: chạy beam nhỏ trước, chỉ câu chưa chắc mới chạy beam lớn hơn.

Mỗi cấp k là một cấu hình beam (ví dụ N=4, 16, 64) đã chạy độc lập cho mọi câu.
Với một câu, ta chạy cấp 0; nếu độ tin cậy (lấy từ điểm PRM, không dùng đáp án đúng)
đạt ngưỡng thì dừng, chưa đạt thì chạy thêm cấp kế tiếp. Chi phí là TỔNG token của mọi
cấp đã chạy (không tái sử dụng gì giữa các cấp, nên đây là cách tính bất lợi cho tăng cấp).

So sánh công bằng: "chia đều" ở cùng chi phí trung bình là trộn ngẫu nhiên hai cấu hình
cố định liền kề (ví dụ 30% câu chạy N=16, 70% chạy N=4) — cách này làm được trong thực tế
và cho độ chính xác nội suy tuyến tính theo chi phí.
"""
import numpy as np


def cascade(correct, confidence, tokens, threshold):
    """Chạy tăng cấp với một ngưỡng.

    correct, confidence, tokens: mảng (cấp, câu). Trả về (đúng, chi phí, cấp dừng), mỗi cái (câu,).
    """
    levels, n_questions = correct.shape
    stop = np.full(n_questions, levels - 1)
    for k in range(levels - 1, -1, -1):  # cấp nhỏ nhất đạt ngưỡng
        stop = np.where(confidence[k] >= threshold, k, stop)
    rows = np.arange(n_questions)
    cost = np.cumsum(tokens, axis=0)[stop, rows]
    return correct[stop, rows], cost, stop


def mixture(correct, tokens, budget):
    """Độ chính xác từng câu khi trộn hai cấu hình cố định liền kề để chi phí trung bình bằng `budget`.

    Trả về (độ chính xác kỳ vọng từng câu, chi phí trung bình đạt được).
    Ngoài khoảng chi phí của các cấu hình thì dùng cấu hình gần nhất.
    """
    mean_cost = tokens.mean(1)
    order = np.argsort(mean_cost)
    costs, accs = mean_cost[order], correct[order].astype(float)
    if budget <= costs[0]:
        return accs[0], costs[0]
    if budget >= costs[-1]:
        return accs[-1], costs[-1]
    k = np.searchsorted(costs, budget) - 1
    p = (budget - costs[k]) / (costs[k + 1] - costs[k])
    return (1 - p) * accs[k] + p * accs[k + 1], budget


def cross_fit(correct, confidence, tokens, thresholds, budget, folds):
    """Chọn ngưỡng trên một nửa (chính xác nhất mà chi phí TB <= budget), áp dụng cho nửa kia.

    Trả về dict: adaptive (đúng từng câu), cost (token từng câu), level (cấp dừng), threshold (mỗi nửa).
    """
    n_questions = correct.shape[1]
    out = {"adaptive": np.zeros(n_questions), "cost": np.zeros(n_questions),
           "level": np.zeros(n_questions, int), "threshold": []}
    runs = [cascade(correct, confidence, tokens, t) for t in thresholds]
    for fold, other in (folds, folds[::-1]):
        best, best_acc = None, -1.0
        for t, (ok, cost, _) in enumerate(runs):
            if cost[other].mean() <= budget and ok[other].mean() > best_acc:
                best, best_acc = t, ok[other].mean()
        if best is None:  # không ngưỡng nào vừa ngân sách: lấy ngưỡng rẻ nhất
            best = int(np.argmin([cost[other].mean() for _, cost, _ in runs]))
        ok, cost, level = runs[best]
        out["adaptive"][fold], out["cost"][fold], out["level"][fold] = ok[fold], cost[fold], level[fold]
        out["threshold"].append(thresholds[best])
    return out
