"""Phan tich ket qua Snell Muc 5 tren Kaggle (CPU): cham lai bang math-verify, bootstrap CI,
ablation cach tong hop diem PRM (Lightman), kiem tra ro ri bin do kho, xuat JSON cho demo."""
import os, re, sys, json, pickle, subprocess, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "math-verify[antlr4_13_2]"], check=True)
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

T0 = time.time()
def log(*a): print(f"[+{(time.time()-T0)/60:.1f}m]", *a, flush=True)

SEED, N_PER_LEVEL, NS, N_RESAMPLES = 0, 40, 64, 16
BUDGETS = [1, 2, 4, 8, 16, 32, 64]
OUT = "/kaggle/working"

found = [d for d, _, fs in os.walk("/kaggle/input") if "samples.pkl" in fs]
assert found, "khong thay samples.pkl"
IN = max(found, key=lambda d: len(os.listdir(d)))
def load(name):
    with open(os.path.join(IN, name), "rb") as f:
        return pickle.load(f)
samples, prm_full = load("samples.pkl"), load("prm_full.pkl")
BEAM = {}
for f in sorted(os.listdir(IN)):
    m = re.fullmatch(r"beam_N(\d+)_M(\d+)\.pkl", f)
    if m:
        res = load(f)
        if len(res) == len(samples):
            BEAM[(int(m[1]), int(m[2]))] = res
log("beam configs:", sorted(BEAM))

from datasets import load_dataset
df = load_dataset("HuggingFaceH4/MATH-500", split="test").to_pandas()
probs = pd.concat([g.sample(n=min(N_PER_LEVEL, len(g)), random_state=SEED)
                   for _, g in df.groupby("level")]).reset_index(drop=True)
P = len(probs)
assert P == len(samples), (P, len(samples))

# ---------------- cham dap an (giu nguyen notebook demo) ----------------
from math_verify import parse, verify
def last_boxed(text):
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    j = text.find("{", idx)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None

def norm_answer(a):
    if a is None:
        return None
    s = a.strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    for t in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "$", " "]:
        s = s.replace(t, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.rstrip(".")
    return s if s else None

def check(pred, gold):
    if norm_answer(pred) == norm_answer(gold):
        return True
    try:
        return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False

CORRECT = {}
def grade(i, text):
    pred = last_boxed(text)
    key = norm_answer(pred)
    if key is None:
        return None, False
    if (i, key) not in CORRECT:
        CORRECT[(i, key)] = check(pred, probs.answer[i])
    return key, CORRECT[(i, key)]

def key_correct(i, key):
    return key is not None and CORRECT.get((i, key), False)

for i in range(P):
    for s, st in zip(samples[i], prm_full[i]):
        s["key"], s["correct"] = grade(i, s["text"])
        s["last"], s["min"], s["prod"] = st[-1], min(st), float(np.prod(st))
for (N, M), res in BEAM.items():
    for i in range(P):
        if res[i]["key"] is not None:
            CORRECT.setdefault((i, res[i]["key"]), res[i]["correct"])
pass1 = np.array([np.mean([s["correct"] for s in samples[i]]) for i in range(P)])
log(f"pass@1 = {pass1.mean():.3f}  (kiem tra: 0.331)")

# ---------------- Best-of-N / majority (cung tap con nhu notebook plot) ----------------
def majority(S):
    c = Counter(s["key"] for s in S if s["key"] is not None)
    return c.most_common(1)[0][0] if c else None
def weighted(S, f="last"):
    agg = defaultdict(float)
    for s in S:
        if s["key"] is not None:
            agg[s["key"]] += s[f]
    return max(agg, key=agg.get) if agg else None
def naive(S, f="last"):
    return max(S, key=lambda s: s[f])["key"]

MAJ, BASE = "Majority", "PRM Best-of-N weighted"
rng = np.random.default_rng(SEED)
SUBSETS = {N: [[np.arange(NS)] if N >= NS else [rng.choice(NS, N, replace=False) for _ in range(N_RESAMPLES)]
               for _ in range(P)] for N in BUDGETS}
def run(fn):
    return {N: np.array([np.mean([key_correct(i, fn([samples[i][j] for j in idx])) for idx in SUBSETS[N][i]])
                         for i in range(P)]) for N in BUDGETS}
acc = {}
for N, a in run(majority).items(): acc[(MAJ, N)] = a
for N, a in run(lambda S: weighted(S, "last")).items(): acc[(BASE, N)] = a
log("done majority + BoN weighted(last)")
ABL = {}
for f in ("min", "prod"):
    for N, a in run(lambda S, f=f: weighted(S, f)).items(): ABL[(f"BoN weighted ({f})", N)] = a
for f in ("last", "min", "prod"):
    for N, a in run(lambda S, f=f: naive(S, f)).items(): ABL[(f"BoN naive ({f})", N)] = a
ABL[(f"BoN weighted (last)", 1)] = acc[(BASE, 1)]
for N in BUDGETS: ABL[("BoN weighted (last)", N)] = acc[(BASE, N)]
log("done ablation")

SQRT, FOUR = "Beam (M=√N)", "Beam (M=4)"
for (N, M), res in BEAM.items():
    a = np.array([float(res[i]["correct"]) for i in range(P)])
    if M == 4: acc[(FOUR, N)] = a
    if M * M == N: acc[(SQRT, N)] = a
    if M != 4 and M * M != N: acc[(f"Beam (M={M})", N)] = a

# ---------------- bootstrap CI (theo cau hoi) ----------------
B = 2000
BOOT = np.random.default_rng(1).integers(0, P, size=(B, P))
def ci_all(a):
    a = np.asarray(a, float); m = a[BOOT].mean(1) * 100
    return float(a.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def ci_diff(a, b):
    d = np.asarray(a, float) - np.asarray(b, float); m = d[BOOT].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def ci_sub(a, ids):
    a = np.asarray(a, float)[ids]
    bi = np.random.default_rng(2).integers(0, len(ids), size=(B, len(ids)))
    m = a[bi].mean(1) * 100
    return float(a.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

TAB = {k: ci_all(v) for k, v in acc.items()}
rows = [dict(method=k[0], N=k[1], acc=v[0], lo=v[1], hi=v[2]) for k, v in sorted(TAB.items(), key=lambda kv: (kv[0][0], kv[0][1]))]
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/accuracy_table.csv", index=False)
print(tab.pivot(index="N", columns="method", values="acc").round(1).to_string())
print("\n95% CI:")
for r in rows: print(f"  {r['method']:<26} N={r['N']:<3} {r['acc']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]")

DIFFS = []
def add_diff(name, a, b, N):
    d = ci_diff(a, b); DIFFS.append(dict(name=name, N=N, diff=d[0], lo=d[1], hi=d[2], sig=bool(d[1] > 0 or d[2] < 0)))
for N in BUDGETS[1:]: add_diff("BoN weighted - Majority", acc[(BASE, N)], acc[(MAJ, N)], N)
for N in (4, 16, 64):
    if (FOUR, N) in acc: add_diff("Beam(M=4) - BoN weighted", acc[(FOUR, N)], acc[(BASE, N)], N)
    if (SQRT, N) in acc: add_diff("Beam(M=√N) - BoN weighted", acc[(SQRT, N)], acc[(BASE, N)], N)
if (SQRT, 64) in acc and (FOUR, 64) in acc: add_diff("Beam(M=8) - Beam(M=4) @64", acc[(SQRT, 64)], acc[(FOUR, 64)], 64)
for f in ("min", "prod"): add_diff(f"BoN weighted(last) - BoN weighted({f})", acc[(BASE, 64)], ABL[(f"BoN weighted ({f})", 64)], 64)
print("\nPaired differences (95% CI, bootstrap theo cau hoi):")
for d in DIFFS: print(f"  {d['name']:<42} N={d['N']:<3} {d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] {'*' if d['sig'] else ''}")

# ---------------- AUROC cua PRM theo cach tong hop ----------------
y = [s["correct"] for i in range(P) for s in samples[i]]
AUROC = {f: float(roc_auc_score(y, [s[f] for i in range(P) for s in samples[i]])) for f in ("last", "min", "prod")}
print("\nAUROC:", {k: round(v, 3) for k, v in AUROC.items()})

# ---------------- bin do kho + compute-optimal ----------------
def to_bins(x):
    r = pd.Series(-np.asarray(x)).rank(method="first")
    return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int).values
pred_score = np.array([np.mean([s["last"] for s in samples[i]]) for i in range(P)])
BINS = {"oracle": to_bins(pass1), "predicted": to_bins(pred_score)}
def strategies_for(N):
    return [BASE] + sorted({m for (m, n) in acc if n == N and m.startswith("Beam")})
def compute_optimal(bins, N, reps=50, seed=0):
    r = np.random.default_rng(seed)
    A = np.stack([acc[(s, N)] for s in strategies_for(N)])
    tot = []
    for _ in range(reps):
        got = np.zeros(P)
        for b in range(1, 6):
            idx = r.permutation(np.where(bins == b)[0]); h = len(idx) // 2
            folds = [idx[:h], idx[h:]]
            for f in (0, 1):
                tr, te = folds[1 - f], folds[f]
                got[te] = A[int(A[:, tr].mean(1).argmax()), te]
        tot.append(got.mean())
    return float(np.mean(tot)) * 100
CO_NS = sorted({N for (m, N) in acc if m.startswith("Beam")})
CO = {k: [compute_optimal(BINS[k], N) for N in CO_NS] for k in BINS}

# kiem tra ro ri: bin tinh tu 32 mau doc lap, BoN@16 do tren 32 mau con lai
pass1_A = np.array([np.mean([s["correct"] for s in samples[i][:32]]) for i in range(P)])
BINS_A = to_bins(pass1_A)
CO["oracle_indep32"] = [compute_optimal(BINS_A, N) for N in CO_NS]
agree = float((BINS_A == BINS["oracle"]).mean())
rS = np.random.default_rng(7)
bonB16 = np.array([np.mean([key_correct(i, weighted([samples[i][32:][j] for j in rS.choice(32, 16, replace=False)]))
                            for _ in range(16)]) for i in range(P)])
print(f"\nBin tu 32 mau doc lap trung bin tu 64 mau: {agree*100:.0f}% (con lai lech toi 1-2 bin)")
for kind, b in (("bin tu 64 mau", BINS["oracle"]), ("bin tu 32 mau doc lap", BINS_A)):
    print(f"  [{kind}] BoN@16 (nua con lai) / Beam M=4 @16 theo bin:",
          [f"{bonB16[b==k].mean()*100:.0f}/{acc[(FOUR,16)][b==k].mean()*100:.0f}" for k in range(1, 6)])

bon = {N: acc[(BASE, N)].mean() * 100 for N in BUDGETS}
print("\nCompute-optimal:")
print(pd.DataFrame({"BoN": [bon[N] for N in CO_NS], **{k: v for k, v in CO.items()}}, index=pd.Index(CO_NS, name="N")).round(1).to_string())

# ---------------- Hinh 3 phai: theo bin (oracle) ----------------
BIN_ROWS = []
for N in (4, 16, 64):
    for name in (BASE, FOUR, SQRT):
        if (name, N) not in acc: continue
        for b in range(1, 6):
            ids = np.where(BINS["oracle"] == b)[0]
            m, lo, hi = ci_sub(acc[(name, N)], ids)
            BIN_ROWS.append(dict(N=N, method=name, bin=b, acc=m, lo=lo, hi=hi, n=int(len(ids))))
print("\nTheo bin (oracle):")
print(pd.DataFrame(BIN_ROWS).pivot_table(index=["N", "method"], columns="bin", values="acc").round(0).to_string())

# ---------------- hinh ----------------
C = {MAJ: "#eb6834", BASE: "#2a78d6", FOUR: "#1baf7a", SQRT: "#eda100"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "legend.frameon": False})
def ser(m):
    Ns = sorted(N for (mm, N) in TAB if mm == m)
    return Ns, [TAB[(m, N)] for N in Ns]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for m, mk in ((MAJ, "o"), (BASE, "o"), (FOUR, "s"), (SQRT, "^")):
    Ns, v = ser(m)
    ys = [x[0] for x in v]; lo = [x[1] for x in v]; hi = [x[2] for x in v]
    ax.plot(Ns, ys, marker=mk, ls="-" if m in (MAJ, BASE) else "--", lw=2, color=C[m], label=m, mec="white")
    ax.fill_between(Ns, lo, hi, color=C[m], alpha=0.13, lw=0)
ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS, BUDGETS)
ax.set_xlabel("Generation budget N"); ax.set_ylabel("MATH accuracy (%)")
ax.set_title("Search voi PRM (Qwen2.5-0.5B, 200 cau), vung to = CI 95%", loc="left", fontsize=11)
ax.legend(fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_ci.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, N in zip(axs, (16, 64)):
    for k, name in enumerate((BASE, FOUR, SQRT)):
        if (name, N) not in acc: continue
        rr = [r for r in BIN_ROWS if r["N"] == N and r["method"] == name]
        x = np.arange(1, 6) + (k - 1) * 0.27
        ax.bar(x, [r["acc"] for r in rr], 0.26, color=C[name], label=name,
               yerr=[[r["acc"] - r["lo"] for r in rr], [r["hi"] - r["acc"] for r in rr]], error_kw=dict(lw=0.8, capsize=2))
    ax.set_title(f"N={N}: accuracy theo bin do kho (1=de, 5=kho)", loc="left", fontsize=10); ax.set_xlabel("Bin do kho")
axs[0].set_ylabel("Accuracy (%)"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_right_bins.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ALLN = dict(ABL); ALLN[(MAJ, 1)] = acc[(MAJ, 1)]
for name, col, ls in (("BoN weighted (last)", "#2a78d6", "-"), ("BoN weighted (min)", "#1baf7a", "-"), ("BoN weighted (prod)", "#eda100", "-"),
                      ("BoN naive (last)", "#2a78d6", ":"), ("BoN naive (min)", "#1baf7a", ":"), ("BoN naive (prod)", "#eda100", ":")):
    ax.plot(BUDGETS, [ALLN[(name, N)].mean() * 100 for N in BUDGETS], marker="o", ms=4, ls=ls, lw=2, color=col, label=name)
ax.plot(BUDGETS, [acc[(MAJ, N)].mean() * 100 for N in BUDGETS], color=C[MAJ], lw=2, label=MAJ)
ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS, BUDGETS); ax.set_xlabel("N"); ax.set_ylabel("MATH accuracy (%)")
ax.set_title("Cach tong hop diem PRM (last / min / prod), weighted vs naive", loc="left", fontsize=10)
ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(f"{OUT}/fig_ablation.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for name in (MAJ, BASE):
    Ns, v = ser(name); ax.plot(Ns, [x[0] for x in v], marker="o", lw=2, color=C[name], label=name)
ax.plot(CO_NS, CO["oracle"], marker="s", lw=2, color="#1baf7a", label="Compute-optimal (oracle)")
ax.plot(CO_NS, CO["predicted"], marker="^", ls="--", lw=2, color="#eda100", label="Compute-optimal (predicted)")
ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS, BUDGETS); ax.set_xlabel("N"); ax.set_ylabel("MATH accuracy (%)")
ax.set_title("Compute-optimal vs Best-of-N", loc="left", fontsize=11); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_compute_optimal.png"); plt.close(fig)

# ---------------- xuat JSON cho demo ----------------
def js(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))
lv = pd.Series(pass1).groupby(probs.level.values).mean()
curves = dict(
    meta=dict(model="Qwen2.5-0.5B-Instruct", prm="Skywork-o1-Open-PRM-Qwen-2.5-1.5B", problems=P, samples_per_problem=NS,
              n_per_level=N_PER_LEVEL, pass1=float(pass1.mean()), bootstrap=B, budgets=BUDGETS),
    accuracy=rows, diffs=DIFFS, auroc=AUROC, compute_optimal=dict(N=CO_NS, **CO),
    bins=BIN_ROWS, pass1_by_level={int(k): float(v) for k, v in lv.items()},
    split_check=dict(agree_bin=agree,
                     bon16_heldout_by_bin_A=[float(bonB16[BINS_A == k].mean() * 100) for k in range(1, 6)],
                     bon16_heldout_by_bin_all=[float(bonB16[BINS["oracle"] == k].mean() * 100) for k in range(1, 6)],
                     beam4_16_by_bin_A=[float(acc[(FOUR, 16)][BINS_A == k].mean() * 100) for k in range(1, 6)],
                     beam4_16_by_bin_all=[float(acc[(FOUR, 16)][BINS["oracle"] == k].mean() * 100) for k in range(1, 6)]),
)
json.dump(curves, open(f"{OUT}/curves.json", "w", encoding="utf-8"), ensure_ascii=False, default=js)

bon64 = np.array([key_correct(i, weighted(samples[i])) for i in range(P)])
maj64 = np.array([key_correct(i, majority(samples[i])) for i in range(P)])
b64 = BEAM.get((64, 8)) or BEAM[max(BEAM)]
beam64 = np.array([b64[i]["correct"] for i in range(P)])
rescue = [i for i in range(P) if (not maj64[i]) and bon64[i] and beam64[i]]
fooled = [i for i in range(P) if maj64[i] and (not bon64[i])]
rs = np.random.default_rng(3)
chosen = {}
if rescue:
    for i in rs.choice(rescue, min(8, len(rescue)), replace=False): chosen[int(i)] = "rescue"
if fooled:
    for i in rs.choice(fooled, min(4, len(fooled)), replace=False): chosen[int(i)] = "prm_fooled"
for lvl in sorted(probs.level.unique()):
    cand = [i for i in range(P) if probs.level[i] == lvl and i not in chosen and 0.15 <= pass1[i] <= 0.85]
    if cand:
        for i in rs.choice(cand, min(3, len(cand)), replace=False): chosen[int(i)] = "typical"
log(f"demo problems: {len(chosen)} (rescue={len(rescue)}, fooled={len(fooled)} tong the)")

aligned = tot = 0
demo = []
for i, tag in sorted(chosen.items()):
    sm = []
    for j, s in enumerate(samples[i]):
        sc = [round(float(x), 4) for x in prm_full[i][j]]
        lines = [l for l in s["text"].split("\n") if l.strip()]
        tot += 1
        d = dict(key=s["key"], correct=bool(s["correct"]), last=round(float(s["last"]), 4), min=round(float(s["min"]), 4), ntok=int(s["ntok"]))
        if len(lines) == len(sc):
            aligned += 1; d["steps"] = [[l, v] for l, v in zip(lines, sc)]
        else:
            d["text"] = s["text"]; d["scores"] = sc
        sm.append(d)
    demo.append(dict(idx=i, tag=tag, level=int(probs.level[i]), subject=str(probs.subject[i]), problem=probs.problem[i],
                     gold=probs.answer[i], pass1=float(pass1[i]), bin_oracle=int(BINS["oracle"][i]),
                     picks=dict(majority=majority(samples[i]), bon=weighted(samples[i]),
                                beams={f"N{N}_M{M}": dict(key=r[i]["key"], correct=bool(r[i]["correct"]), text=r[i]["text"], last=float(r[i]["last"]))
                                       for (N, M), r in sorted(BEAM.items())}),
                     samples=sm))
log(f"buoc PRM khop dong: {aligned}/{tot} ({aligned/tot*100:.0f}%)")
json.dump(demo, open(f"{OUT}/problems_demo.json", "w", encoding="utf-8"), ensure_ascii=False, default=js)
for fn in sorted(os.listdir(OUT)):
    print(f"{fn:<28} {os.path.getsize(os.path.join(OUT, fn))/1024:.0f} KB")
log("xong")
