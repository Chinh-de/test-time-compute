"""Sinh notebook Kaggle chứa toàn bộ mã nguồn từ repo. Không sửa notebook sinh ra, sửa mã rồi build lại.

    python kaggle/build_notebook.py --config smoke --stages sample,score,beam_4_2,greedy
    kaggle kernels push -p kaggle/build --accelerator NvidiaTeslaT4
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "build"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=["smoke", "full"])
    parser.add_argument("--stages", required=True)
    parser.add_argument("--user", default="chinhde", help="tài khoản Kaggle")
    parser.add_argument("--name", help="tên notebook, mặc định ttc-<config>")
    parser.add_argument("--input-kernel", action="append", default=[], help="user/notebook để chạy tiếp")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    dirty = git("status", "--porcelain", "--", "src", "scripts", "configs", "data", "kaggle",
                "requirements-gpu.txt")
    if dirty and not args.allow_dirty:
        raise SystemExit("Mã chưa commit hết:\n" + dirty)
    commit = git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    name = args.name or f"ttc-{args.config}"

    sources = sorted([*ROOT.glob("src/ttc/*.py"), *ROOT.glob("scripts/*.py"), ROOT / "configs" / f"{args.config}.yaml",
                      ROOT / "requirements-gpu.txt"])
    problems = (ROOT / "data" / "math500.jsonl").read_text(encoding="utf-8").splitlines()
    # Notebook chỉ mang đề, đáp án và level (không mang lời giải mẫu) để file gọn
    data = "\n".join(json.dumps({k: json.loads(l)[k] for k in ("problem", "answer", "level", "subject")})
                     for l in problems) + "\n"

    cells = [markdown(f"# {name}\n\nSinh tự động từ commit `{commit}` bằng `kaggle/build_notebook.py`.\n"
                      f"Bước chạy: `{args.stages}`"),
             code("import os\nfor d in ['src/ttc', 'scripts', 'configs', 'data', 'results']:\n"
                  "    os.makedirs(d, exist_ok=True)\n"
                  f"os.environ['PYTHONPATH'] = 'src'\nos.environ['TTC_COMMIT'] = '{commit}'\n"
                  "os.environ['VLLM_ATTENTION_BACKEND'] = 'TRITON_ATTN'  # T4 không có FlashAttention-2\n"
                  "os.environ['TOKENIZERS_PARALLELISM'] = 'false'")]
    cells.append(markdown("## Mã nguồn"))
    for path in sources:
        rel = path.relative_to(ROOT).as_posix()
        cells.append(code(f"%%writefile {rel}\n" + path.read_text(encoding="utf-8")))
    cells.append(code("%%writefile data/math500.jsonl\n" + data))
    cells.append(markdown("## Cài đặt"))
    cells.append(code("!pip install -q -r requirements-gpu.txt\n"
                      "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
                      "!python -c \"import torch, vllm, transformers; "
                      "print(torch.__version__, vllm.__version__, transformers.__version__)\""))
    if args.input_kernel:
        # Chép checkpoint của lần chạy trước để bỏ qua phần đã xong
        cells.append(code("import glob, shutil\n"
                          f"for src in glob.glob('/kaggle/input/**/results/{args.config}', recursive=True):\n"
                          f"    shutil.copytree(src, 'results/{args.config}', dirs_exist_ok=True)\n"
                          "    print('chạy tiếp từ', src)"))
    cells.append(markdown("## Chạy"))
    cells.append(code(f"!python scripts/run_gpu.py --config configs/{args.config}.yaml --stages {args.stages}"))
    cells.append(code(f"!ls -la results/{args.config}/raw && cat results/{args.config}/meta.json | head -50"))

    OUT.mkdir(parents=True, exist_ok=True)
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
    (OUT / "run.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{name}", "title": name, "code_file": "run.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": args.input_kernel,
    }, indent=2), encoding="utf-8")
    size = (OUT / "run.ipynb").stat().st_size / 1024
    print(f"{OUT / 'run.ipynb'} ({size:.0f} KB, {len(cells)} ô, commit {commit})")


if __name__ == "__main__":
    main()
