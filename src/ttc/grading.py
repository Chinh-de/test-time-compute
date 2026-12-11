r"""Trích đáp án trong \boxed{} và so với đáp án đúng."""
import os
import re
from functools import lru_cache

# math-verify giới hạn thời gian bằng đa tiến trình, hỏng trên Windows (mọi phép so thành "sai")
TIMEOUT = None if os.name == "nt" else 5


def last_boxed(text):
    r"""Nội dung của \boxed{} (hoặc \fbox{}) cuối cùng, hỗ trợ ngoặc lồng nhau."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:k]
    return None


def norm_answer(answer):
    """Chuẩn hoá chuỗi đáp án. Kết quả cũng là khoá để gom phiếu."""
    if answer is None:
        return None
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", answer.strip())
    for token in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "$", " "]:
        s = s.replace(token, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    return s.rstrip(".") or None


@lru_cache(maxsize=None)
def is_correct(pred, gold):
    """So chuỗi chuẩn hoá trước, chưa khớp thì dùng math-verify so tương đương toán học."""
    if norm_answer(pred) == norm_answer(gold):
        return True
    from math_verify import parse, verify
    try:
        target, guess = (parse("\\boxed{" + a + "}", parsing_timeout=TIMEOUT) for a in (gold, pred))
        return bool(verify(target, guess, timeout_seconds=TIMEOUT))
    except Exception:  # math-verify có thể lỗi với biểu thức hỏng: coi là sai
        return False


def grade(text, gold):
    """Trả về (khoá đáp án, đúng hay sai)."""
    pred = last_boxed(text)
    key = norm_answer(pred)
    if key is None:
        return None, False
    return key, is_correct(pred, gold)
