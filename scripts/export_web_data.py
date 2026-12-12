"""Xuất dữ liệu cho trang demo web (web/public/data/*.json) từ results/full500.

    python scripts/export_web_data.py

Cần chạy scripts/analyze_full500.py trước (đọc các bảng .csv). CPU, khoảng 5-10 phút.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttc.full500 import load_samples, old_and_new, read_jsonl  # noqa: E402
from ttc.grading import grade  # noqa: E402

RES = ROOT / "results" / "full500"
OUT = ROOT / "web" / "public" / "data"
LEVELS = (4, 16, 64)
BEAMS = {4: 2, 16: 4, 64: 8}
PER_LEVEL, RESCUE = 3, 9           # số câu minh họa mỗi mức khó + số câu "PRM cứu đa số"


def table(name):
    with open(RES / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{k: (float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v) for k, v in r.items()}
            for r in rows]


def vote(finals, how="sum"):
    votes, right = {}, {}
    for (key, ok), score in finals:
        if key is None:
            continue
        value = score * score if how == "sq" else score
        votes[key] = votes.get(key, 0.0) + value
        right[key] = ok
    return bool(right[max(votes, key=votes.get)]) if votes else False


def confidence(finals):
    if not any(key is not None for (key, _), _ in finals):
        return 0.0
    return max(score for _, score in finals)


def pick_questions(questions, correct, answers, prm):
    """Chọn câu minh họa: đều theo mức khó, thêm các câu mà PRM cứu được đáp án đa số."""
    rng = np.random.default_rng(0)
    levels = np.array([q["level"] for q in questions])
    n = correct.shape[0]
    maj, weighted = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(n):
        score, count = {}, {}
        for j in range(64):
            a = answers[i, j]
            if a >= 0:
                score[a] = score.get(a, 0.0) + prm[i, j]
                count[a] = count.get(a, 0) + 1
        if count:
            top_count, top_score = max(count, key=count.get), max(score, key=score.get)
            maj[i] = any(correct[i, j] for j in range(64) if answers[i, j] == top_count)
            weighted[i] = any(correct[i, j] for j in range(64) if answers[i, j] == top_score)
    rescue = np.flatnonzero(weighted & ~maj & (correct.mean(1) > 0.1))
    chosen = list(rng.choice(rescue, min(RESCUE, len(rescue)), replace=False))
    for level in range(1, 6):
        pool = [i for i in np.flatnonzero(levels == level) if i not in chosen and 0 < correct[i].mean() < 1]
        chosen += list(rng.choice(pool, min(PER_LEVEL, len(pool)), replace=False))
    return sorted(int(i) for i in chosen), rescue


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    questions, correct, answers, prm, tokens = load_samples(RES / "data")
    samples = read_jsonl(RES / "data" / "samples.jsonl.gz")
    steps = read_jsonl(RES / "data" / "prm.jsonl.gz")
    chosen, rescue = pick_questions(questions, correct, answers, prm)

    # ---------- màn 1: một câu, nhiều lời giải ----------
    items, aligned = [], 0
    for i in chosen:
        q, sols = questions[i], []
        order = np.random.default_rng(i).permutation(64)     # thứ tự ngẫu nhiên cố định
        for j in order:
            text = samples[q["i"]]["samples"][j]["text"]
            scores = [round(float(s), 3) for s in steps[q["i"]]["steps"][j]]
            parts = [p for p in text.split("\n\n") if p.strip()]
            aligned += len(parts) == len(scores)
            sols.append({"text": text, "ok": bool(correct[i, j]), "ans": int(answers[i, j]),
                         "steps": scores, "parts": parts if len(parts) == len(scores) else None})
        items.append({"i": q["i"], "level": q["level"], "problem": q["problem"], "gold": q["answer"],
                      "solutions": sols})
    print(f"{len(items)} câu minh họa; {aligned}/{len(items) * 64} lời giải khớp số bước với điểm PRM")
    (OUT / "questions.json").write_text(json.dumps(items, ensure_ascii=False, separators=(",", ":")), "utf-8")

    # ---------- màn 3: cascade chạy được trong trình duyệt ----------
    gold = {q["i"]: q["answer"] for q in questions}
    runs = {n: read_jsonl(RES / "data" / f"beam_N{n}_M{m}.jsonl.gz") for n, m in BEAMS.items()}
    old, new = old_and_new(ROOT)
    levels = np.array([questions[i]["level"] for i in range(500)])
    rows = {k: [] for k in ("single", "pooled", "conf", "tokens")}
    for i in range(500):
        fin = {n: [(grade(f["text"], gold[i]), f["score"]) for f in runs[n][i]["finals"]] for n in LEVELS}
        rows["single"].append([int(vote(fin[n])) for n in LEVELS])
        rows["pooled"].append([int(vote(sum((fin[m] for m in LEVELS[:k + 1]), []), "sq")) for k in range(3)])
        rows["conf"].append([round(confidence(fin[n]), 4) for n in LEVELS])
        rows["tokens"].append([int(runs[n][i]["tokens"]) for n in LEVELS])
    cascade = {"levels": list(LEVELS), "isNew": [int(i in set(new)) for i in range(500)],
               "level": [int(v) for v in levels], **rows}
    (OUT / "cascade.json").write_text(json.dumps(cascade, separators=(",", ":")), "utf-8")

    # ---------- bảng kết quả ----------
    tables = {name: table(f"{name}.csv") for name in
              ("accuracy", "by_difficulty", "pretrain_vs_testtime", "beam_improvements", "adaptive")}
    (OUT / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print("xong:", ", ".join(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
