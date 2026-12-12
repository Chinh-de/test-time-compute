"""Chấm nhanh 500 câu trên CPU: chỉ chấm mỗi cặp (đáp án, đáp án đúng) một lần, song song, có timeout.

Trên Windows math-verify tắt timeout (xem grading.py), một biểu thức khó có thể treo rất lâu.
Ở đây mỗi cặp chạy trong tiến trình con; quá `timeout` giây thì coi là sai và ghi lại.
Kết quả lưu vào cache JSON để lần sau không phải chấm lại.
"""
import json
import multiprocessing as mp
import time
from pathlib import Path

from .grading import is_correct, last_boxed, norm_answer


def extract(text):
    """(chuỗi trong \\boxed cuối, khoá đã chuẩn hoá) hoặc (None, None)."""
    pred = last_boxed(text)
    key = norm_answer(pred)
    return (pred, key) if key is not None else (None, None)


def grade_pairs(pairs, cache_path, workers=None, timeout=20.0, log=print):
    """Trả về {(pred, gold): bool}. Cặp đã có trong cache thì không chấm lại."""
    cache_path = Path(cache_path)
    done = {}
    if cache_path.exists():
        done = {(a, b): ok for a, b, ok in json.loads(cache_path.read_text("utf-8"))["pairs"]}
    todo = []
    for pred, gold in set(pairs) - set(done):
        if norm_answer(pred) == norm_answer(gold):
            done[pred, gold] = True               # khớp chuỗi: không cần math-verify
        else:
            todo.append((pred, gold))
    timeouts = []
    if todo:
        start = time.time()
        log(f"Chấm {len(todo)} cặp bằng math-verify ...")
        with mp.get_context("spawn").Pool(workers or max(1, mp.cpu_count() - 1)) as pool:
            jobs = [(pair, pool.apply_async(is_correct, pair)) for pair in todo]
            deadline = None
            for k, (pair, job) in enumerate(jobs, 1):
                # timeout tính từ lúc chờ đến job này; job treo chỉ giữ một tiến trình con
                try:
                    done[pair] = bool(job.get(timeout))
                except mp.TimeoutError:
                    done[pair] = False
                    timeouts.append(pair)
                if k % 2000 == 0:
                    log(f"  {k}/{len(todo)} cặp, {time.time() - start:.0f}s")
            pool.terminate()                       # bỏ các job còn treo
        log(f"Xong trong {time.time() - start:.0f}s, {len(timeouts)} cặp quá {timeout:.0f}s (coi là sai)")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"pairs": [[a, b, ok] for (a, b), ok in done.items()],
                                      "timeouts": [list(p) for p in timeouts]}, ensure_ascii=False), "utf-8")
    return done
