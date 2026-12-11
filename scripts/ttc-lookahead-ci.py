"""Lookahead search (Snell Sec 5.2) va nhieu cua beam: CI cap theo cau hoi."""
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
print("ttc-results:", IN)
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

ldirs = [d for d, _, fs in os.walk("/kaggle/input") if "la3_N4_M2.pkl" in fs]
assert ldirs, "khong thay la3_N4_M2.pkl"; LD = ldirs[0]; print("lookahead:", LD)
LA4, LA16 = load(f"{LD}/la3_N4_M2.pkl"), load(f"{LD}/la3_N16_M4.pkl")
R1, R2 = load(f"{LD}/beam_N16_M4_rep1.pkl"), load(f"{LD}/beam_N16_M4_rep2.pkl")
for nm, r in (("LA4", LA4), ("LA16", LA16), ("R1", R1), ("R2", R2)): assert len(r) == P, (nm, len(r))
def arr(r): return np.array([float(r[i]["correct"]) for i in range(P)])
B16 = [arr(BEAM[(16, 4)]), arr(R1), arr(R2)]; B16m = np.mean(B16, 0)
B4 = arr(BEAM[(4, 2)]); LA4a, LA16a = arr(LA4), arr(LA16)
print("beam N16 M4, 3 lan chay:", [round(x.mean() * 100, 1) for x in B16], "TB", round(B16m.mean() * 100, 1))
print("beam N4 M2 (1 lan):", round(B4.mean() * 100, 1), "| lookahead k=3 N4 M2:", round(LA4a.mean() * 100, 1), "| lookahead k=3 N16 M4:", round(LA16a.mean() * 100, 1))
dis = [float((B16[a] != B16[b]).mean()) for a, b in ((0, 1), (0, 2), (1, 2))]
print("ty le cau khac ket qua giua 2 lan chay beam N16 M4:", [round(x * 100, 1) for x in dis])

B = 4000
BOOT = np.random.default_rng(21).integers(0, P, size=(B, P))
def ci(d, ids=None):
    d = np.asarray(d, float)
    if ids is not None:
        d = d[ids]; bi = np.random.default_rng(22).integers(0, len(ids), size=(B, len(ids))); m = d[bi].mean(1) * 100
    else: m = d[BOOT].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
CMP = []
def add(name, a, b, note=""):
    m, lo, hi = ci(np.asarray(a) - np.asarray(b))
    CMP.append(dict(name=name, diff=m, lo=lo, hi=hi, sig=bool(lo > 0 or hi < 0), note=note))
add("Lookahead k=3 (N=4,M=2) - Beam (N=4,M=2)", LA4a, B4, "cung N, chi phi lookahead gap 4 lan")
add("Lookahead k=3 (N=16,M=4) - Beam (N=16,M=4) [TB 3 lan]", LA16a, B16m, "cung N, chi phi gap 4 lan")
add("Lookahead k=3 (N=16,M=4) - Beam (N=16,M=4) [lan 1]", LA16a, B16[0])
add("Beam (N=16,M=4) lan 2 - lan 1 (nhieu cua beam)", B16[1], B16[0])
add("Beam (N=16,M=4) lan 3 - lan 1 (nhieu cua beam)", B16[2], B16[0])
bon16, bon64 = acc[(BASE, 16)], acc[(BASE, 64)]
add("Lookahead (N=4,M=2) [chi phi 16] - BoN@16", LA4a, bon16, "cung chi phi N*(k+1)=16")
add("Lookahead (N=4,M=2) [chi phi 16] - Beam (N=16,M=4)", LA4a, B16m, "cung chi phi 16")
add("Lookahead (N=16,M=4) [chi phi 64] - BoN@64", LA16a, bon64, "cung chi phi 64")
add("Lookahead (N=16,M=4) [chi phi 64] - Beam (N=64,M=4)", LA16a, arr(BEAM[(64, 4)]), "cung chi phi 64")
add("Lookahead (N=16,M=4) [chi phi 64] - Beam (N=64,M=8)", LA16a, arr(BEAM[(64, 8)]), "cung chi phi 64")
print("\nSo sanh cap (diem %, CI 95% bootstrap theo cau hoi):")
for c in CMP: print(f"  {c['name']:<62} {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {'*' if c['sig'] else ''}  {c['note']}")

BINR = []
for b in range(1, 6):
    ids = np.where(BINS == b)[0]
    BINR.append(dict(bin=b, beam16=float(B16m[ids].mean() * 100), la16=float(LA16a[ids].mean() * 100), bon64=float(bon64[ids].mean() * 100),
                     la16_minus_beam16=ci(LA16a - B16m, ids)))
print("\nTheo bin (oracle 64 mau chung): beam16(TB) | lookahead16 | BoN@64")
for r in BINR: print(f"  bin {r['bin']}: {r['beam16']:.0f} | {r['la16']:.0f} | {r['bon64']:.0f}   LA-beam {r['la16_minus_beam16'][0]:+.1f} [{r['la16_minus_beam16'][1]:+.1f}, {r['la16_minus_beam16'][2]:+.1f}]")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 4.8))
Ns = [1, 2, 4, 8, 16, 32, 64]
ax.plot(Ns, [acc[(BASE, n)].mean() * 100 for n in Ns], "o-", color="#2a78d6", lw=2, label="PRM Best-of-N weighted")
ax.plot([4, 16, 64], [B4.mean() * 100, B16m.mean() * 100, arr(BEAM[(64, 4)]).mean() * 100], "s--", color="#1baf7a", lw=2, label="Beam (chi phi = N)")
ax.errorbar([16], [B16m.mean() * 100], yerr=[[B16m.mean() * 100 - min(x.mean() for x in B16) * 100], [max(x.mean() for x in B16) * 100 - B16m.mean() * 100]], color="#1baf7a", capsize=4)
ax.plot([16, 64], [LA4a.mean() * 100, LA16a.mean() * 100], "^-", color="#d6336c", lw=2, label="Lookahead k=3 (chi phi = N*(k+1))")
ax.set_xscale("log", base=2); ax.set_xticks(Ns, Ns); ax.set_xlabel("Chi phi sinh (so loi giai/buoc sinh ra, quy ve N)"); ax.set_ylabel("MATH accuracy (%)")
ax.set_title("Lookahead vs beam vs Best-of-N theo chi phi", loc="left", fontsize=10); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_lookahead.png", dpi=170); plt.close(fig)
json.dump(dict(acc=dict(beam_N16_M4_runs=[float(x.mean() * 100) for x in B16], beam_N4_M2=float(B4.mean() * 100),
                        la3_N4_M2=float(LA4a.mean() * 100), la3_N16_M4=float(LA16a.mean() * 100)),
               run_to_run_disagree=dis, comparisons=CMP, bins=BINR), open(f"{OUT}/lookahead_ci.json", "w"), ensure_ascii=False)
print("xong")
