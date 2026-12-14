"""Xuất dữ liệu cho trang demo web (web/public/data) từ dữ liệu thô 500 câu.

    python scripts/export_web_data.py

Đọc results/full500/data/*.jsonl.gz và các bảng .csv của scripts/analyze_full500.py.
Chấm đáp án qua cache results/full500/cache/grades.json (cặp nào chưa có mới chấm bằng math-verify).

Ghi ra:
  summary.json   bảng kết quả cho tab Tổng quan
  runs.json      các lần chạy giai đoạn 500 câu: cấu hình, số liệu, log tái hiện từ dữ liệu
  index.json     500 câu: thông tin câu, đúng/sai và token của từng chiến thuật
  q/<i>.json     chi tiết một câu (mọi lời giải, điểm PRM từng bước, lời giải cuối của beam,
                 lookahead, greedy). Không commit, tạo lại bằng script này.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")       # console Windows mặc định cp1252

from ttc.fastgrade import extract, grade_pairs  # noqa: E402
from ttc.full500 import old_and_new, read_jsonl  # noqa: E402

RES = ROOT / "results" / "full500"
DATA = RES / "data"
OUT = ROOT / "web" / "public" / "data"
NS = (1, 2, 4, 8, 16, 32, 64)
BEAMS = {4: 2, 16: 4, 64: 8}
LOOKS = {4: ["lookahead_N4_M2_k3"], 16: ["lookahead_N16_M4_k3_part1", "lookahead_N16_M4_k3_part2"]}
GREEDY = ("0.5B", "1.5B", "3B", "7B")
CASCADE_T = 0.8                       # ngưỡng cố định (beam_improvements.csv)
KAGGLE = "https://www.kaggle.com/code/"
DATA_COMMIT = "884bf0c"


# ---------------------------------------------------------------- đọc dữ liệu

def load():
    raw = {"samples": read_jsonl(DATA / "samples.jsonl.gz"), "prm": read_jsonl(DATA / "prm.jsonl.gz"),
           "beam": {n: read_jsonl(DATA / f"beam_N{n}_M{m}.jsonl.gz") for n, m in BEAMS.items()},
           "greedy": {s: read_jsonl(DATA / f"greedy_Qwen2.5-{s}.jsonl.gz") for s in GREEDY},
           "look": {}, "look_parts": {}}
    for n, files in LOOKS.items():
        merged = {}
        raw["look_parts"][n] = []
        for name in files:                # phần sau ghi đè phần trước, như analyze_lookahead.py
            part = read_jsonl(DATA / f"{name}.jsonl.gz")
            raw["look_parts"][n].append((name, len(part)))
            merged.update(part)
        raw["look"][n] = merged
    assert len(raw["samples"]) == 500
    return raw


def texts(raw):
    """Mọi văn bản cần chấm, kèm câu hỏi tương ứng."""
    for i in range(500):
        for s in raw["samples"][i]["samples"]:
            yield i, s["text"]
        for runs in (raw["beam"], raw["look"]):
            for run in runs.values():
                for f in run[i]["finals"]:
                    yield i, f["text"]
        for run in raw["greedy"].values():
            yield i, run[i]["text"]


def grader(raw):
    gold = [raw["samples"][i]["answer"] for i in range(500)]
    extracted, pairs = {}, set()
    for i, text in texts(raw):
        if text not in extracted:
            extracted[text] = extract(text)
        pred = extracted[text][0]
        if pred is not None:
            pairs.add((pred, gold[i]))
    ok = grade_pairs(sorted(pairs), RES / "cache" / "grades.json")

    def grade(i, text):
        """(chuỗi trong \\boxed, khoá chuẩn hoá, đúng)"""
        pred, key = extracted[text]
        return pred, key, bool(pred is not None and ok[pred, gold[i]])
    return grade


# ---------------------------------------------------------------- các chiến thuật

def vote(items, how="sum"):
    """items: (khoá, đúng, điểm). Đáp án có tổng điểm lớn nhất (sq: tổng bình phương). Trả về đúng/sai."""
    votes, right = {}, {}
    for key, ok, score in items:
        if key is None:
            continue
        votes[key] = votes.get(key, 0.0) + (score * score if how == "sq" else score)
        right[key] = ok
    return bool(right[max(votes, key=votes.get)]) if votes else False


def first_argmax(values):
    return int(np.argmax(values))


def sample_choice(keys, scores, rule):
    """Như scripts/analyze_full500.sampled với n = 64: lời giải đầu tiên có giá trị lớn nhất."""
    value = []
    for key in keys:
        if key is None:
            value.append(-1)
        elif rule == "majority":
            value.append(sum(k == key for k in keys))
        else:
            value.append(sum(s for k, s in zip(keys, scores) if k == key))
    return first_argmax(value)


def sampled(correct, answers, score, n, rule, draws=300):
    """Độ chính xác kỳ vọng từng câu khi lấy ngẫu nhiên n trong 64 lời giải (giống analyze_full500.py)."""
    q = np.arange(500)
    rng = np.random.default_rng(0)
    acc = np.zeros(500)
    for _ in range(draws):
        idx = rng.permuted(np.tile(np.arange(64), (500, 1)), axis=1)[:, :n]
        a, c, p = (np.take_along_axis(x, idx, 1) for x in (answers, correct, score))
        same = a[:, :, None] == a[:, None, :]
        value = same.sum(2) if rule == "majority" else (same * p[:, None, :]).sum(2)
        acc += c[q, np.where(a >= 0, value, -1).argmax(1)]
    return acc / draws


def co_choices(bins, methods):
    """Phương pháp compute-optimal chọn cho từng nhóm (20 lần chia đôi x 2 nửa), như analyze_full500.optimal."""
    out = {}
    for budget in (4, 16, 64):
        cand = {name: v for name, (n, v) in methods.items() if n <= budget}
        table = []
        for k in range(5):
            count = {}
            for seed in range(20):
                half = np.random.default_rng(seed).random(500) < 0.5
                for fit in (half, ~half):
                    best = max(cand, key=lambda name: cand[name][fit & (bins == k)].mean())
                    count[best] = count.get(best, 0) + 1
            table.append(sorted(([name, c / 40] for name, c in count.items()), key=lambda x: -x[1]))
        out[budget] = table
    return out


# ---------------------------------------------------------------- bảng csv

def table(name):
    path = RES / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    return [{k: num(v) for k, v in r.items()} for r in rows]


CLAIMS = [  # đối chiếu với Snell và cộng sự (2024): các nhận định chính, so bằng đại lượng tương đối
    ["Best-of-N có trọng số tốt hơn majority voting", "§5.3", "+9,1 điểm ở N = 64", "Khớp"],
    ["Beam tốt hơn Best-of-N khi ngân sách nhỏ", "§5.3", "+9,3 điểm ở N = 16", "Khớp"],
    ["Lợi thế của beam giảm, rồi đảo chiều khi ngân sách lớn", "§5.3",
     "Có thu hẹp, nhưng chưa đảo chiều đến N = 64", "Một phần"],
    ["Lookahead không đáng chi phí", "§5.3", "−12,0 và −6,6 điểm so với beam ở cùng chi phí", "Khớp"],
    ["Compute-optimal tiết kiệm hơn 4 lần tính toán so với Best-of-N", "§5.3",
     "Tiết kiệm ít nhất 4 lần (N = 16 so với N = 64), nhưng nhờ beam", "Khớp"],
    ["Chọn phương pháp theo độ khó tốt hơn dùng một phương pháp cố định", "§3.1",
     "Ở N ≤ 16 không khác dùng beam", "Không khớp"],
    ["Mô hình nhỏ thắng mô hình lớn hơn khoảng 14 lần ở cùng FLOPs", "§7",
     "Chỉ thắng mô hình lớn hơn khoảng 3 lần", "Không khớp"],
]

# ---------------------------------------------------------------- log các lần chạy

def fmt(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def per_level(levels, ok):
    return [round(float(np.mean(ok[levels == lv])) * 100, 1) for lv in range(1, 6)]


def run_entry(rid, title, kind, notebooks, config, files, stats, log, levels, acc, extra=None):
    entry = {"id": rid, "title": title, "kind": kind, "notebooks": [[n, KAGGLE + n] for n in notebooks],
             "config": config, "files": files, "stats": stats, "log": log,
             "byLevel": per_level(levels, acc) if acc is not None else None}
    if extra:
        entry.update(extra)
    return entry


def finals_stats(run):
    counts = np.array([len(run[i]["finals"]) for i in range(500)])
    tokens = np.array([run[i]["tokens"] for i in range(500)])
    return counts, tokens


def build_runs(raw, G, levels, acc, sample_ok, sample_key, sample_tok, sample_cut, prm_last, nsteps):
    runs = []
    n_cut = int(sample_cut.sum())
    no_box = int((sample_key < 0).sum())
    log = [
        "$ kaggle: chinhde/ttc-full500-samples  (GPU T4 x2, vLLM)",
        "model  = Qwen/Qwen2.5-0.5B-Instruct   temperature = 0.8   max_tokens = 1024   seed = 0",
        "prompt = \"Please reason step by step, and put your final answer within \\boxed{}.\"",
        "sinh 64 lời giải cho mỗi câu ...",
        f"  500/500 câu, {fmt(500 * 64, 0)} lời giải, {fmt(sample_tok.sum(), 0)} token "
        f"(TB {fmt(sample_tok.mean(), 0)} token/lời giải)",
        f"  {fmt(n_cut, 0)} lời giải bị cắt ở 1024 token ({fmt(100 * n_cut / sample_tok.size)}%)",
        "→ samples.jsonl.gz",
        "$ chấm lại trên CPU (math-verify, so với đáp án chuẩn)",
        f"  {fmt(no_box, 0)} lời giải không có \\boxed{{}} ({fmt(100 * no_box / sample_tok.size)}%) → tính là sai",
        f"  pass@1 = {fmt(100 * sample_ok.mean())}%   (trung bình 64 lời giải độc lập)",
        f"  câu có ít nhất 1 lời giải đúng: {int(sample_ok.any(1).sum())}/500",
        f"  majority@64 = {fmt(100 * acc['maj64'].mean())}%   Best-of-N có trọng số @64 = {fmt(100 * acc['bon64'].mean())}%",
    ]
    runs.append(run_entry(
        "samples", "Sinh 64 lời giải mỗi câu", "GPU", ["chinhde/ttc-full500-samples"],
        {"Mô hình": "Qwen2.5-0.5B-Instruct", "Nhiệt độ": "0,8", "Token tối đa": "1024", "Số lời giải/câu": "64"},
        ["samples.jsonl.gz"],
        [["Lời giải", fmt(500 * 64, 0)], ["Token/lời giải (TB)", fmt(sample_tok.mean(), 0)],
         ["Bị cắt ở 1024 token", f"{fmt(100 * n_cut / sample_tok.size)}%"],
         ["Không có \\boxed{}", f"{fmt(100 * no_box / sample_tok.size)}%"],
         ["pass@1", f"{fmt(100 * sample_ok.mean())}%"], ["Best-of-N @64", f"{fmt(100 * acc['bon64'].mean())}%"]],
        log, levels, sample_ok.mean(1)))

    ok_scores, bad_scores = prm_last[sample_ok], prm_last[~sample_ok]
    log = [
        "$ kaggle: chinhde/ttc-full500-samples  (cùng notebook, sau bước sinh)",
        "prm = Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B   bước = mỗi dòng không rỗng",
        f"chấm {fmt(500 * 64, 0)} lời giải, {fmt(nsteps.sum(), 0)} bước (TB {fmt(nsteps.mean())} bước/lời giải)",
        "→ prm.jsonl.gz",
        "$ phân tích trên CPU",
        f"  điểm bước cuối TB: lời giải đúng {fmt(ok_scores.mean(), 3)}, lời giải sai {fmt(bad_scores.mean(), 3)}",
        "  ECE (10 khoảng) = 0,027  (xem extras_prm_calibration.csv)",
    ]
    runs.append(run_entry(
        "prm", "PRM chấm điểm từng bước", "GPU", ["chinhde/ttc-full500-samples"],
        {"PRM": "Skywork-o1-Open-PRM-Qwen-2.5-1.5B", "Tách bước": "mỗi dòng không rỗng",
         "Điểm lời giải": "điểm bước cuối"},
        ["prm.jsonl.gz"],
        [["Bước được chấm", fmt(nsteps.sum(), 0)], ["Bước/lời giải (TB)", fmt(nsteps.mean())],
         ["Điểm TB lời giải đúng", fmt(ok_scores.mean(), 3)], ["Điểm TB lời giải sai", fmt(bad_scores.mean(), 3)]],
        log, levels, None, {"calibration": table("extras_prm_calibration.csv")}))

    for n, m in BEAMS.items():
        counts, tokens = finals_stats(raw["beam"][n])
        empty = int(sum(not any(G(i, f["text"])[1] is not None for f in raw["beam"][n][i]["finals"])
                        for i in range(500)))
        a = acc[f"beam{n}"]
        log = [
            "$ kaggle: chinhde/ttc-full500-beam (chiều xuôi) + -beam-rev (chiều ngược) + -beam-gap (lấp chỗ thiếu)",
            f"beam search N = {n}, M = {m}: giữ {n // m} tiền tố tốt nhất mỗi vòng, mỗi tiền tố sinh {m} bước tiếp",
            "temperature = 0.8   step_max_tokens = 256   max_rounds = 40   bước dừng ở \"\\n\\n\"",
            "PRM chấm từng tiền tố, chọn theo điểm bước cuối",
            "gộp ba phiên theo chỉ số câu → 500/500 câu, không trùng",
            f"  lời giải hoàn chỉnh/câu: min {counts.min()}, trung vị {int(np.median(counts))}, max {counts.max()}",
            f"  token sinh: TB {fmt(tokens.mean(), 0)}/câu (Best-of-N {n} mẫu ≈ {fmt(sample_tok.mean() * n, 0)})",
            f"→ beam_N{n}_M{m}.jsonl.gz",
            "$ chấm lại trên CPU, chọn đáp án bằng tổng điểm PRM theo đáp án",
            f"  {empty} câu không có lời giải nào chứa \\boxed{{}} → tính là sai",
            f"  độ chính xác = {fmt(100 * a.mean())}%",
        ]
        runs.append(run_entry(
            f"beam{n}", f"Beam search N = {n}", "GPU",
            ["chinhde/ttc-full500-beam", "chinhde/ttc-full500-beam-rev", "chinhde/ttc-full500-beam-gap"],
            {"N": str(n), "M": str(m), "Nhiệt độ": "0,8", "Token/bước": "256", "Số vòng tối đa": "40"},
            [f"beam_N{n}_M{m}.jsonl.gz"],
            [["Độ chính xác", f"{fmt(100 * a.mean())}%"], ["Token/câu (TB)", fmt(tokens.mean(), 0)],
             ["Lời giải hoàn chỉnh/câu", f"{counts.min()}–{counts.max()} (trung vị {int(np.median(counts))})"],
             ["Câu không có \\boxed{}", str(empty)]],
            log, levels, a))

    notebooks = {4: ["bodoict/ttc-lookahead500-n4"],
                 16: ["bodoict/ttc-lookahead500-n16", "bodoict/ttc-lookahead500-n16-tail"]}
    for n, files in LOOKS.items():
        counts, tokens = finals_stats(raw["look"][n])
        a = acc[f"look{n}"]
        parts = raw["look_parts"][n]
        log = [f"$ kaggle: {', '.join(notebooks[n])}",
               f"lookahead search N = {n}, M = {BEAMS[n]}, k = 3: chấm mỗi tiền tố sau khi đi thử thêm 3 bước ở nhiệt độ 0",
               f"chi phí ≈ N·(k+1) = {4 * n} lời giải"]
        for name, count in parts:
            log.append(f"  {name}.jsonl.gz: {count} câu")
        if len(parts) > 1:
            log.append(f"gộp theo chỉ số câu (phần sau ghi đè phần trước) → {len(raw['look'][n])}/500 câu")
        log += [f"  token sinh: TB {fmt(tokens.mean(), 0)}/câu (beam N = {n}: "
                f"{fmt(np.mean([raw['beam'][n][i]['tokens'] for i in range(500)]), 0)})",
                f"  độ chính xác = {fmt(100 * a.mean())}%  (beam N = {n}: {fmt(100 * acc[f'beam{n}'].mean())}%, "
                f"beam N = {min(64, 4 * n)}: {fmt(100 * acc[f'beam{min(64, 4 * n)}'].mean())}%)"]
        runs.append(run_entry(
            f"look{n}", f"Lookahead search N = {n}, k = 3", "GPU", notebooks[n],
            {"N": str(n), "M": str(BEAMS[n]), "k": "3", "Chi phí": f"{4 * n} lời giải"},
            [f"{f}.jsonl.gz" for f in files],
            [["Độ chính xác", f"{fmt(100 * a.mean())}%"], ["Token/câu (TB)", fmt(tokens.mean(), 0)],
             ["Lời giải hoàn chỉnh/câu", f"{counts.min()}–{counts.max()}"]],
            log, levels, a))

    for s in GREEDY:
        run = raw["greedy"][s]
        tok = np.array([run[i]["ntok"] for i in range(500)])
        cut = sum(run[i]["finish"] == "length" for i in range(500))
        a = acc[f"greedy{s}"]
        log = ["$ kaggle: chinhde/ttc-full500-greedy",
               f"model = Qwen/Qwen2.5-{s}-Instruct   temperature = 0 (greedy)   max_tokens = 1024"
               + ("   tensor_parallel = 2" if s == "7B" else ""),
               f"  500/500 câu, TB {fmt(tok.mean(), 0)} token/câu, {cut} câu bị cắt ở 1024 token",
               f"→ greedy_Qwen2.5-{s}.jsonl.gz",
               "$ chấm lại trên CPU",
               f"  độ chính xác = {fmt(100 * a.mean())}%"]
        runs.append(run_entry(
            f"greedy{s}", f"Greedy Qwen2.5-{s}", "GPU", ["chinhde/ttc-full500-greedy"],
            {"Mô hình": f"Qwen2.5-{s}-Instruct", "Nhiệt độ": "0", "Token tối đa": "1024"},
            [f"greedy_Qwen2.5-{s}.jsonl.gz"],
            [["Độ chính xác", f"{fmt(100 * a.mean())}%"], ["Token/câu (TB)", fmt(tok.mean(), 0)],
             ["Bị cắt", str(cut)]],
            log, levels, a))

    bi = table("beam_improvements.csv")
    log = ["$ python scripts/analyze_full500.py   (CPU, đọc dữ liệu thô ở trên)",
           "chấm lại mọi lời giải bằng math-verify",
           "Best-of-N, majority: trung bình 300 lần lấy ngẫu nhiên N trong 64 lời giải → accuracy.csv",
           "nhóm độ khó oracle (tỉ lệ đúng trên 64 lời giải), compute-optimal chọn trên nửa này đo trên nửa kia,"
           " 20 lần chia → by_difficulty.csv",
           "đổi pretrain lấy test-time: N_eq = M + 3(M−1)/R, so với greedy 1.5B/3B/7B → pretrain_vs_testtime.csv",
           "beam theo bậc 4 → 16 → 64 (dừng khi điểm PRM cao nhất ≥ ngưỡng), gộp PRM² → beam_improvements.csv"]
    for r in bi or []:
        log.append(f"  {r['method']:<30} {r['questions']:<18} {fmt(r['accuracy'])}%  "
                   f"{'+' if r['diff'] >= 0 else ''}{fmt(r['diff'])} [{fmt(r['ci_low'])}; {fmt(r['ci_high'])}]"
                   f"  N TB {fmt(r['mean_N'])}  token TB {fmt(r['mean_tokens'], 0)}")
    runs.append(run_entry(
        "analysis", "Tính kết quả từ dữ liệu thô", "CPU", [],
        {"Script": "scripts/analyze_full500.py", "Chấm đáp án": "math-verify",
         "Khoảng tin cậy": "95%, bootstrap ghép cặp theo câu (4 000 lần lấy mẫu lại)"},
        ["accuracy.csv", "by_difficulty.csv", "pretrain_vs_testtime.csv", "beam_improvements.csv"],
        [["Bảng kết quả", "4 file .csv"], ["Số câu", "500"]],
        log, levels, None))
    return runs


# ---------------------------------------------------------------- chi tiết một câu

def split_steps(text, scores):
    parts = [line for line in text.split("\n") if line.strip()]
    return parts if len(parts) == len(scores) else None


def main():
    raw = load()
    print("chấm đáp án ...")
    G = grader(raw)
    old, new = old_and_new(ROOT)
    is_new = np.zeros(500, bool)
    is_new[new] = True
    levels = np.array([raw["samples"][i]["level"] for i in range(500)])

    # mảng 500 x 64 cho lời giải độc lập
    sample_ok = np.zeros((500, 64), bool)
    sample_key = np.full((500, 64), -1)
    prm_last = np.zeros((500, 64))
    sample_tok = np.zeros((500, 64), int)
    sample_cut = np.zeros((500, 64), bool)
    nsteps = np.zeros((500, 64), int)
    keys_of = []
    for i in range(500):
        codes, keys = {}, []
        for j, s in enumerate(raw["samples"][i]["samples"]):
            _, key, ok = G(i, s["text"])
            sample_ok[i, j] = ok
            keys.append(key)
            if key is not None:
                sample_key[i, j] = codes.setdefault(key, len(codes))
            steps = raw["prm"][i]["steps"][j]
            prm_last[i, j], nsteps[i, j] = steps[-1], len(steps)
            sample_tok[i, j], sample_cut[i, j] = s["ntok"], s["finish"] == "length"
        keys_of.append(keys)

    # đúng/sai từng câu cho các chiến thuật
    acc, tok = {}, {}
    acc["maj64"] = np.array([sample_ok[i, sample_choice(keys_of[i], prm_last[i], "majority")] for i in range(500)])
    acc["bon64"] = np.array([sample_ok[i, sample_choice(keys_of[i], prm_last[i], "weighted")] for i in range(500)])
    acc["naive64"] = np.array([sample_ok[i, int(np.argmax(np.where(sample_key[i] >= 0, prm_last[i], -1)))]
                               for i in range(500)])
    for name in ("maj64", "bon64", "naive64"):
        tok[name] = sample_tok.sum(1)
    finals = {}
    for n in BEAMS:
        finals["beam", n] = [[(*G(i, f["text"])[1:], f["score"]) for f in raw["beam"][n][i]["finals"]]
                             for i in range(500)]
        acc[f"beam{n}"] = np.array([vote(finals["beam", n][i]) for i in range(500)])
        tok[f"beam{n}"] = np.array([raw["beam"][n][i]["tokens"] for i in range(500)])
    for n in LOOKS:
        finals["look", n] = [[(*G(i, f["text"])[1:], f["score"]) for f in raw["look"][n][i]["finals"]]
                             for i in range(500)]
        acc[f"look{n}"] = np.array([vote(finals["look", n][i]) for i in range(500)])
        tok[f"look{n}"] = np.array([raw["look"][n][i]["tokens"] for i in range(500)])
    for s in GREEDY:
        acc[f"greedy{s}"] = np.array([G(i, raw["greedy"][s][i]["text"])[2] for i in range(500)])
        tok[f"greedy{s}"] = np.array([raw["greedy"][s][i]["ntok"] for i in range(500)])

    # beam theo bậc, gộp PRM², ngưỡng cố định
    stop_at = np.zeros(500, int)
    casc_ok, casc_tok = np.zeros(500, bool), np.zeros(500, int)
    tiers = list(BEAMS)
    for i in range(500):
        stop = len(tiers) - 1
        for k, n in enumerate(tiers):
            f = finals["beam", n][i]
            conf = max((s for key, _, s in f), default=0.0) if any(key is not None for key, _, _ in f) else 0.0
            if conf >= CASCADE_T:
                stop = k
                break
        stop_at[i] = stop
        casc_ok[i] = vote(sum((finals["beam", n][i] for n in tiers[:stop + 1]), []), "sq")
        casc_tok[i] = sum(raw["beam"][n][i]["tokens"] for n in tiers[:stop + 1])
    acc["cascade"], tok["cascade"] = casc_ok, casc_tok

    # nhóm độ khó và compute-optimal
    bins, pbins = np.empty(500, int), np.empty(500, int)
    for k, part in enumerate(np.array_split(np.argsort(-sample_ok.mean(1), kind="stable"), 5)):
        bins[part] = k
    for k, part in enumerate(np.array_split(np.argsort(-prm_last.mean(1), kind="stable"), 5)):
        pbins[part] = k
    print("Best-of-N / majority kỳ vọng theo N ...")
    exp_maj = {n: sampled(sample_ok, sample_key, prm_last, n, "majority") for n in NS}
    exp_bon = {n: sampled(sample_ok, sample_key, prm_last, n, "weighted") for n in NS}
    methods = {**{f"Best-of-N {n}": (n, exp_bon[n]) for n in NS},
               **{f"Beam {n}": (n, acc[f"beam{n}"].astype(float)) for n in BEAMS}}
    co = co_choices(bins, methods)

    OUT.mkdir(parents=True, exist_ok=True)
    for old_file in ("questions.json", "cascade.json", "tables.json"):
        (OUT / old_file).unlink(missing_ok=True)

    # ---------- index.json ----------
    strategies = [
        ["greedy0.5B", "Greedy 0,5B", "Một lời giải", "1 lời giải, nhiệt độ 0"],
        ["maj64", "Majority @64", "Lời giải độc lập", "64 lời giải, chọn đáp án nhiều phiếu nhất"],
        ["naive64", "PRM cao nhất @64", "Lời giải độc lập", "64 lời giải, chọn lời giải có điểm PRM cao nhất"],
        ["bon64", "Best-of-N @64", "Lời giải độc lập",
         "64 lời giải, cộng điểm PRM theo đáp án, chọn đáp án có tổng lớn nhất"],
        ["beam4", "Beam N=4", "Tìm kiếm với PRM", "beam search N=4, M=2"],
        ["beam16", "Beam N=16", "Tìm kiếm với PRM", "beam search N=16, M=4"],
        ["beam64", "Beam N=64", "Tìm kiếm với PRM", "beam search N=64, M=8"],
        ["look4", "Lookahead N=4", "Tìm kiếm với PRM", "lookahead k=3, chi phí 16"],
        ["look16", "Lookahead N=16", "Tìm kiếm với PRM", "lookahead k=3, chi phí 64"],
        ["cascade", "Beam theo bậc (cải tiến)", "Cải tiến",
         f"beam 4 → 16 → 64, dừng khi điểm PRM cao nhất ≥ {CASCADE_T}, gộp phiếu PRM²; ngưỡng cố định 0,8 "
         "nên chênh nhẹ so với 68,3% kiểm định chéo trong báo cáo"],
        ["greedy1.5B", "Greedy 1,5B", "Mô hình lớn hơn", "Qwen2.5-1.5B, nhiệt độ 0"],
        ["greedy3B", "Greedy 3B", "Mô hình lớn hơn", "Qwen2.5-3B, nhiệt độ 0"],
        ["greedy7B", "Greedy 7B", "Mô hình lớn hơn", "Qwen2.5-7B, nhiệt độ 0"],
    ]
    index = {
        "strategies": [{"id": a, "label": b, "group": c, "desc": d} for a, b, c, d in strategies],
        # majority và Best-of-N @64: kỳ vọng qua 300 lần xáo thứ tự (hoà phiếu phụ thuộc thứ tự), khớp accuracy.csv
        "ok": {s[0]: [round(float(v), 3) for v in (exp_maj[64] if s[0] == "maj64" else exp_bon[64] if s[0] == "bon64"
                                                   else acc[s[0]])] for s in strategies},
        "tok": {s[0]: [int(v) for v in tok[s[0]]] for s in strategies},
        "exp": {"maj": {n: [round(float(v), 3) for v in exp_maj[n]] for n in NS},
                "bon": {n: [round(float(v), 3) for v in exp_bon[n]] for n in NS}},
        "questions": [{"i": i, "lv": int(levels[i]), "bin": int(bins[i]) + 1, "pbin": int(pbins[i]) + 1,
                       "new": bool(is_new[i]), "p": raw["samples"][i]["problem"][:200],
                       "gold": raw["samples"][i]["answer"], "rate": round(float(sample_ok[i].mean()), 3),
                       "stop": int(stop_at[i])} for i in range(500)],
        "co": co,
        "tieMaj": [int(i) for i in range(500) if 0 < exp_maj[64][i] < 1],
        "cascadeT": CASCADE_T,
    }
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), "utf-8")

    # ---------- q/<i>.json ----------
    shard_dir = OUT / "q"
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir()
    aligned = 0
    for i in range(500):
        answers = {}

        def code(text):
            pred, key, ok = G(i, text)
            if key is None:
                return -1
            if key not in answers:
                answers[key] = [len(answers), pred, ok]
            return answers[key][0]

        samples = []
        for j, s in enumerate(raw["samples"][i]["samples"]):
            scores = [round(float(v), 3) for v in raw["prm"][i]["steps"][j]]
            aligned += split_steps(s["text"], scores) is not None
            samples.append({"t": s["text"], "n": s["ntok"], "cut": s["finish"] == "length", "a": code(s["text"]),
                            "s": scores})

        def search(run):
            row = run[i]
            return {"tok": row["tokens"],
                    "fin": [{"t": f["text"], "s": round(float(f["score"]), 4), "a": code(f["text"])}
                            for f in row["finals"]]}
        shard = {
            "i": i, "lv": int(levels[i]), "problem": raw["samples"][i]["problem"], "gold": raw["samples"][i]["answer"],
            "bin": int(bins[i]) + 1, "pbin": int(pbins[i]) + 1, "new": bool(is_new[i]),
            "samples": samples,
            "beam": {n: search(raw["beam"][n]) for n in BEAMS},
            "look": {n: search(raw["look"][n]) for n in LOOKS},
            "greedy": {s: {"t": raw["greedy"][s][i]["text"], "n": raw["greedy"][s][i]["ntok"],
                           "cut": raw["greedy"][s][i]["finish"] == "length", "a": code(raw["greedy"][s][i]["text"])}
                       for s in GREEDY},
        }
        shard["answers"] = [{"show": pred, "ok": ok} for _, pred, ok in sorted(answers.values())]
        (shard_dir / f"{i}.json").write_text(json.dumps(shard, ensure_ascii=False, separators=(",", ":")), "utf-8")
    print(f"{aligned}/{500 * 64} lời giải khớp số dòng với số điểm PRM")

    # ---------- runs.json, summary.json ----------
    runs = build_runs(raw, G, levels, acc, sample_ok, sample_key, sample_tok, sample_cut, prm_last, nsteps)
    (OUT / "runs.json").write_text(json.dumps({"dataCommit": DATA_COMMIT, "runs": runs}, ensure_ascii=False,
                                              separators=(",", ":")), "utf-8")
    summary = {name: table(f"{name}.csv") for name in
               ("accuracy", "by_difficulty", "pretrain_vs_testtime", "beam_improvements",
                "lookahead_N4", "lookahead_N16", "extras_independent_bins", "extras_prm_calibration")}
    summary["claims"] = CLAIMS
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, separators=(",", ":")), "utf-8")

    for name in ("maj64", "bon64", "beam4", "beam16", "beam64", "look4", "look16", "cascade", "greedy7B"):
        print(f"  {name:<10} {100 * acc[name].mean():5.1f}%")
    print("xong:", OUT)


if __name__ == "__main__":
    main()
