"""Muc 7 (Snell Sec 7): CI 95% bootstrap cap cho (0.5B + compute-optimal test-time) - (model lon greedy)."""
import os, re, sys, json, pickle, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "math-verify[antlr4_13_2]"], check=True)
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED, N_PER_LEVEL, NS, N_RESAMPLES = 0, 40, 64, 16
BUDGETS = [1, 2, 4, 8, 16, 32, 64]
OUT = "/kaggle/working"
found = [d for d, _, fs in os.walk("/kaggle/input") if "samples.pkl" in fs]
IN = max(found, key=lambda d: len(os.listdir(d)))
gdirs = [d for d, _, fs in os.walk("/kaggle/input") if any(f.startswith("greedy_") for f in fs)]
GD = gdirs[0]; print("ttc-results:", IN, "| greedy:", GD)
def load(p):
    with open(p, "rb") as f: return pickle.load(f)
samples, prm_full = load(f"{IN}/samples.pkl"), load(f"{IN}/prm_full.pkl")
BEAM = {}
for f in sorted(os.listdir(IN)):
    m = re.fullmatch(r"beam_N(\d+)_M(\d+)\.pkl", f)
    if m:
        r = load(f"{IN}/{f}")
        if len(r) == len(samples): BEAM[(int(m[1]), int(m[2]))] = r
print("beams:", sorted(BEAM))
from datasets import load_dataset
df = load_dataset("HuggingFaceH4/MATH-500", split="test").to_pandas()
probs = pd.concat([g.sample(n=min(N_PER_LEVEL, len(g)), random_state=SEED) for _, g in df.groupby("level")]).reset_index(drop=True)
P = len(probs); assert P == len(samples)

from math_verify import parse, verify
def last_boxed(text):
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0: return None
    j = text.find("{", idx)
    if j < 0: return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{": depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0: return text[j + 1:k]
    return None
def norm_answer(a):
    if a is None: return None
    s = a.strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    for t in ["\\left", "\\right", "\\!", "\\,", "\;", "\\:", "$", " "]: s = s.replace(t, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^{\\circ}", "").replace("^\\circ", "").rstrip(".")
    return s if s else None
def check(pred, gold):
    if norm_answer(pred) == norm_answer(gold): return True
    try: return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception: return False
CORRECT = {}
def grade(i, text):
    pred = last_boxed(text); key = norm_answer(pred)
    if key is None: return None, False
    if (i, key) not in CORRECT: CORRECT[(i, key)] = check(pred, probs.answer[i])
    return key, CORRECT[(i, key)]
def key_correct(i, key): return key is not None and CORRECT.get((i, key), False)
for i in range(P):
    for s, st in zip(samples[i], prm_full[i]):
        s["key"], s["correct"] = grade(i, s["text"]); s["last"] = st[-1]
for res in BEAM.values():
    for i in range(P):
        if res[i]["key"] is not None: CORRECT.setdefault((i, res[i]["key"]), res[i]["correct"])
pass1 = np.array([np.mean([s["correct"] for s in samples[i]]) for i in range(P)])
print(f"pass@1 0.5B = {pass1.mean():.3f} (kiem tra 0.331)")

def weighted(S):
    agg = defaultdict(float)
    for s in S:
        if s["key"] is not None: agg[s["key"]] += s["last"]
    return max(agg, key=agg.get) if agg else None
BASE = "PRM Best-of-N weighted"
rng = np.random.default_rng(SEED)
SUBSETS = {N: [[np.arange(NS)] if N >= NS else [rng.choice(NS, N, replace=False) for _ in range(N_RESAMPLES)] for _ in range(P)] for N in BUDGETS}
acc = {}
for N in BUDGETS:
    acc[(BASE, N)] = np.array([np.mean([key_correct(i, weighted([samples[i][j] for j in idx])) for idx in SUBSETS[N][i]]) for i in range(P)])
for (N, M), res in BEAM.items(): acc[(f"Beam (N={N}, M={M})", N)] = np.array([float(res[i]["correct"]) for i in range(P)])
def to_bins(x):
    r = pd.Series(-np.asarray(x)).rank(method="first")
    return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int).values
BINS = to_bins(pass1)
STRATS = sorted(acc)
def co_per_q(N, reps=50, seed=0):
    cand = [k for k in STRATS if k[1] <= N]; A = np.stack([acc[k] for k in cand]); r = np.random.default_rng(seed); tot = np.zeros(P)
    for _ in range(reps):
        for b in range(1, 6):
            idx = r.permutation(np.where(BINS == b)[0]); h = len(idx) // 2; folds = [idx[:h], idx[h:]]
            for f in (0, 1):
                tr, te = folds[1 - f], folds[f]; tot[te] += A[int(A[:, tr].mean(1).argmax()), te]
    return tot / reps
CO = {N: co_per_q(N) for N in BUDGETS}
print("CO@N all:", {N: round(CO[N].mean() * 100, 1) for N in BUDGETS})

PARAMS = {"Qwen2.5-0.5B": 0.494e9, "Qwen2.5-1.5B": 1.54e9, "Qwen2.5-3B": 3.09e9, "Qwen2.5-7B": 7.62e9}
GREEDY = {}
for fn in sorted(os.listdir(GD)):
    m = re.fullmatch(r"greedy_(Qwen2\.5-[\d.]+B)-Instruct\.pkl", fn)
    if not m or m[1] == "Qwen2.5-0.5B": continue
    g = load(os.path.join(GD, fn))["res"]
    GREEDY[m[1]] = np.array([float(grade(i, r["text"])[1]) for i, r in enumerate(g)])
    print(m[1], "greedy acc", round(GREEDY[m[1]].mean() * 100, 1))

B = 4000
BOOT = np.random.default_rng(11).integers(0, P, size=(B, P))
def ci_ids(d, ids):
    d = np.asarray(d, float)[ids]
    bi = np.random.default_rng(12).integers(0, len(ids), size=(B, len(ids)))
    m = d[bi].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
ROWS = []
for model, g in GREEDY.items():
    M = PARAMS[model] / PARAMS["Qwen2.5-0.5B"]
    for R in (22, 0.79, 0.16):
        neq = M + 3 * (M - 1) / R
        Nu = max(n for n in BUDGETS if n <= neq)
        d = CO[Nu] - g
        for grp, ids in [("Tat ca", np.arange(P))] + [(f"Bin {b}", np.where(BINS == b)[0]) for b in range(1, 6)]:
            m, lo, hi = ci_ids(d[ids], np.arange(len(ids))) if grp != "Tat ca" else ci_ids(d, ids)
            ROWS.append(dict(model=model, M=round(M, 1), R=R, N_eq=round(neq, 1), N_dung=Nu, nhom=grp,
                             test_time=float(CO[Nu][ids].mean() * 100), greedy=float(g[ids].mean() * 100),
                             diff=m, lo=lo, hi=hi, sig=bool(lo > 0 or hi < 0), truncated=bool(neq > 64)))
tab = pd.DataFrame(ROWS); tab.to_csv(f"{OUT}/sec7_ci_table.csv", index=False)
print("\nTat ca cau (diff = test-time - greedy, diem %, CI 95% bootstrap cap theo cau hoi):")
for r in ROWS:
    if r["nhom"] == "Tat ca":
        print(f"  {r['model']:<13} R={r['R']:<5} N_eq={r['N_eq']:<6} N_dung={r['N_dung']:<3} {r['test_time']:.1f} vs {r['greedy']:.1f}  diff {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] {'*' if r['sig'] else ''}{' (N_eq>64, cat)' if r['truncated'] else ''}")
print("\nTheo bin (chi in cac dong co y nghia):")
for r in ROWS:
    if r["nhom"] != "Tat ca" and r["sig"]:
        print(f"  {r['model']:<13} R={r['R']:<5} {r['nhom']:<6} {r['test_time']:.0f} vs {r['greedy']:.0f}  {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]")
print("so dong theo bin co y nghia:", sum(1 for r in ROWS if r["nhom"] != "Tat ca" and r["sig"]), "/", sum(1 for r in ROWS if r["nhom"] != "Tat ca"))

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, model in zip(axs, GREEDY):
    for k, R in enumerate((22, 0.79, 0.16)):
        r = [x for x in ROWS if x["model"] == model and x["R"] == R and x["nhom"] == "Tat ca"][0]
        ax.errorbar(k, r["diff"], yerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", color="#2a78d6" if r["sig"] else "#9b9a92", capsize=4, ms=7)
    ax.axhline(0, color="#6b6a63", lw=1); ax.set_xticks([0, 1, 2], ["R=22", "R=0.79", "R=0.16"]); ax.set_title(model, loc="left", fontsize=10); ax.grid(alpha=.3)
axs[0].set_ylabel("test-time - greedy (diem %)\n>0: test-time thang")
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_ci.png", dpi=160); plt.close(fig)
json.dump(ROWS, open(f"{OUT}/sec7_ci.json", "w"), ensure_ascii=False)
print("xong")
