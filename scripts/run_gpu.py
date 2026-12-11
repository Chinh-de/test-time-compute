"""Chạy các bước cần GPU, có checkpoint nên chạy lại sẽ bỏ qua phần đã xong.

    python scripts/run_gpu.py --config configs/full.yaml --stages sample,score,beam_16_4

Bước: sample, score, greedy, beam_<N>_<M>, look<k>_<N>_<M>.
Mỗi bước chạy trong một tiến trình riêng để giải phóng hết bộ nhớ GPU.
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import yaml

from ttc.store import load_problems, read_rows, write_rows

SEARCH = re.compile(r"(beam|look(\d+))_(\d+)_(\d+)")


def log(*parts):
    print(f"[{time.strftime('%H:%M:%S')}]", *parts, flush=True)


def chunked(items, size):
    return [items[k:k + size] for k in range(0, len(items), size)]


def run_chunks(path, todo, size, work, label):
    """work(danh sách i) -> các dòng. Lưu sau mỗi đợt; dừng sớm nếu sắp quá hạn."""
    rows = read_rows(path)
    todo = [i for i in todo if i not in rows]
    log(f"{label}: còn {len(todo)} câu")
    deadline = float(os.environ.get("TTC_DEADLINE", "inf"))
    started, last = time.time(), 0.0
    batches = chunked(todo, size)
    for k, batch in enumerate(batches, 1):
        if time.time() + 1.3 * last > deadline:
            log(f"{label}: sắp hết giờ, dừng ở {len(rows)} câu (đã lưu)")
            return
        t0 = time.time()
        for row in work(batch):
            rows[row["i"]] = row
        write_rows(path, rows)
        last = time.time() - t0
        eta = (time.time() - started) / k * (len(batches) - k) / 60
        log(f"{label}: {k}/{len(batches)} đợt | đợt này {last:.0f}s | còn ~{eta:.0f} phút")


def run_stage(stage, cfg, out):
    problems = load_problems(cfg["data"], cfg.get("limit"))
    ids = list(range(len(problems)))
    texts = [p["problem"] for p in problems]
    raw = os.path.join(out, "raw")
    search = SEARCH.fullmatch(stage)

    if search or stage in ("sample", "score"):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from ttc.models import PRM, Policy

    if stage == "sample":
        policy = Policy(cfg["policy_model"], seed=cfg["seed"])

        def work(batch):
            outputs = policy.generate([(texts[i], "") for i in batch], n=cfg["n_samples"],
                                      temperature=cfg["temperature"], max_tokens=cfg["max_tokens"])
            return [{"i": i, "samples": [{k: c[k] for k in ("text", "ntok", "finish")} for c in comps]}
                    for i, comps in zip(batch, outputs)]

        run_chunks(f"{raw}/samples.jsonl.gz", ids, cfg["chunk"], work, stage)

    elif stage == "score":
        samples = read_rows(f"{raw}/samples.jsonl.gz")
        prm = PRM(cfg["prm_model"])

        def work(batch):
            flat = [(i, s["text"]) for i in batch for s in samples[i]["samples"]]
            steps = iter(prm.score([texts[i] for i, _ in flat], [t for _, t in flat]))
            return [{"i": i, "steps": [[round(x, 4) for x in next(steps)] for _ in samples[i]["samples"]]}
                    for i in batch]

        run_chunks(f"{raw}/prm.jsonl.gz", sorted(samples), cfg["chunk"], work, stage)

    elif stage.startswith("greedy:"):
        spec = cfg["greedy_models"][int(stage.split(":")[1])]
        name = spec["repo"].split("/")[-1]
        path = f"{raw}/greedy_{name}.jsonl.gz"
        if len(read_rows(path)) >= len(ids):
            log(f"{name}: đã xong")
            return
        policy = Policy(spec["repo"], seed=cfg["seed"], tensor_parallel_size=spec["tp"],
                        gpu_memory_utilization=0.85, max_num_seqs=128)

        def work(batch):
            outputs = policy.generate([(texts[i], "") for i in batch], temperature=0.0,
                                      max_tokens=cfg["max_tokens"])
            return [{"i": i, **{k: c[k] for k in ("text", "ntok", "finish")}}
                    for i, (c,) in zip(batch, outputs)]

        run_chunks(path, ids, 100, work, name)

    elif search:
        from ttc.search import beam_search
        lookahead, N, M = int(search[2] or 0), int(search[3]), int(search[4])
        policy = Policy(cfg["policy_model"], seed=cfg["seed"])
        prm = PRM(cfg["prm_model"])
        # N lớn thì xử lý ít câu mỗi đợt, để checkpoint thường xuyên
        size = max(cfg["chunk"], cfg["chunk"] * 16 // N)

        def work(batch):
            results = beam_search([texts[i] for i in batch], policy, prm, N, M, lookahead=lookahead,
                                  temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                                  step_max_tokens=cfg["step_max_tokens"], max_rounds=cfg["max_rounds"])
            for i, r in zip(batch, results):
                r["i"] = i
                if i >= cfg["tree_questions"]:
                    del r["tree"]  # chỉ giữ cây của vài câu đầu để file không quá lớn
            return results

        run_chunks(f"{raw}/{stage}.jsonl.gz", ids, size, work, stage)

    else:
        raise SystemExit(f"Không biết bước: {stage}")


def write_meta(cfg, stages, out):
    """Ghi lại ai chạy cái gì: mỗi lần chạy thêm một mục."""
    path = os.path.join(out, "meta.json")
    history = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split("\n")
    history.append({"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                    "commit": os.environ.get("TTC_COMMIT", "unknown"), "stages": stages,
                    "gpus": [g for g in gpus if g], "python": platform.python_version(), "config": cfg})
    os.makedirs(out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stages", required=True)
    parser.add_argument("--out", help="mặc định results/<tên config>")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = args.out or os.path.join("results", cfg["name"])
    stages = args.stages.split(",")

    if os.environ.get("TTC_CHILD"):
        run_stage(stages[0], cfg, out)
        return

    write_meta(cfg, stages, out)
    os.environ["TTC_CHILD"] = "1"
    os.environ.setdefault("TTC_DEADLINE", str(time.time() + cfg["time_limit_h"] * 3600))
    expanded = []
    for stage in stages:
        expanded += [f"greedy:{k}" for k in range(len(cfg["greedy_models"]))] if stage == "greedy" else [stage]
    failed = []
    for stage in expanded:
        t0 = time.time()
        code = subprocess.run([sys.executable, __file__, "--config", args.config, "--stages", stage,
                               "--out", out]).returncode
        log(f"== {stage}: {'xong' if code == 0 else f'LỖI {code}'} sau {(time.time() - t0) / 60:.1f} phút")
        if code:
            failed.append(stage)
            if stage in ("sample", "score"):
                break  # các bước sau phụ thuộc vào đây
    if failed:
        raise SystemExit(f"Các bước lỗi: {failed}")


if __name__ == "__main__":
    main()
