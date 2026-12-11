"""Đọc dữ liệu và lưu checkpoint dạng jsonl nén. Mỗi dòng là một câu hỏi, có trường "i"."""
import gzip
import json
import os


def load_problems(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def read_rows(path):
    """{i: dòng}. Trả về {} nếu file chưa có."""
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {row["i"]: row for row in map(json.loads, f)}


def write_rows(path, rows):
    """Ghi nguyên tử: ghi file tạm rồi đổi tên, nên đứt giữa chừng không hỏng checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for i in sorted(rows):
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    os.replace(tmp, path)
