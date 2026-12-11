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


C = {MAJ: "#eb6834", BASE: "#2a78d6", FOUR: "#1baf7a", SQRT: "#eda100"}
plt.rcParams.update({"figure.dpi":110,"savefig.dpi":200,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"legend.frameon":False})
def ser(m):
    Ns = sorted(N for (mm, N) in TAB if mm == m)
    return Ns, [TAB[(m, N)] for N in Ns]
def js(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))

# ======================= PHAN MOI: chia bin bang mau DOC LAP (Snell Sec 3.2) =======================
found_b = [d for d, _, fs in os.walk("/kaggle/input") if "samples_bin.pkl" in fs]
assert found_b, "khong thay samples_bin.pkl"
IB = found_b[0]
def loadb(n):
    with open(os.path.join(IB, n), "rb") as f:
        return pickle.load(f)
samples_b, prm_b = loadb("samples_bin.pkl"), loadb("prm_bin.pkl")
assert len(samples_b) == P and len(prm_b) == P, (len(samples_b), len(prm_b))
NB = len(samples_b[0]); log("bo mau doc lap:", NB, "mau/cau")
for i in range(P):
    for s, st in zip(samples_b[i], prm_b[i]):
        s["key"], s["correct"] = grade(i, s["text"]); s["last"] = st[-1]
pass1_B = np.array([np.mean([s["correct"] for s in samples_b[i]]) for i in range(P)])
pred_B = np.array([np.mean([s["last"] for s in samples_b[i]]) for i in range(P)])
print(f"pass@1 (mau doc lap) = {pass1_B.mean():.3f}  vs mau cu {pass1.mean():.3f}")
print(f"tuong quan pass@1 moi vs cu: {np.corrcoef(pass1_B, pass1)[0,1]:.3f}")
print(f"tuong quan pass@1 (mau doc lap) vs diem PRM TB: {np.corrcoef(pass1_B, pred_B)[0,1]:.3f}")

BIN_SETS = {
    "oracle_64_chung (cu)": to_bins(pass1),
    "oracle_128_doc_lap": to_bins(pass1_B),
    "predicted_128_doc_lap": to_bins(pred_B),
    "predicted_64_chung (cu)": to_bins(pred_score),
}
agree_new = float((BIN_SETS["oracle_128_doc_lap"] == BIN_SETS["oracle_64_chung (cu)"]).mean())
print(f"bin oracle moi trung bin cu: {agree_new*100:.0f}%")
CO2 = {k: [compute_optimal(b, N) for N in CO_NS] for k, b in BIN_SETS.items()}
print("\nCompute-optimal theo cach chia bin:")
print(pd.DataFrame({"BoN": [bon[N] for N in CO_NS], **CO2}, index=pd.Index(CO_NS, name="N")).round(1).to_string())

BIN_ROWS2 = []
for N in (4, 16, 64):
    for name in (BASE, FOUR, SQRT):
        if (name, N) not in acc: continue
        for b in range(1, 6):
            ids = np.where(BIN_SETS["oracle_128_doc_lap"] == b)[0]
            m, lo, hi = ci_sub(acc[(name, N)], ids)
            BIN_ROWS2.append(dict(N=N, method=name, bin=b, acc=m, lo=lo, hi=hi, n=int(len(ids))))
print("\nTheo bin doc lap (oracle 128):")
print(pd.DataFrame(BIN_ROWS2).pivot_table(index=["N", "method"], columns="bin", values="acc").round(0).to_string())
print("kich thuoc bin:", np.bincount(BIN_SETS["oracle_128_doc_lap"])[1:].tolist())

# bootstrap CI cho compute-optimal (resample cau hoi, chia bin co dinh) so voi BoN
def co_ci(bins, N, reps=300):
    r = np.random.default_rng(5); strats = strategies_for(N)
    A = np.stack([acc[(s, N)] for s in strats]); out = []
    for _ in range(reps):
        idx = r.integers(0, P, P); got = []
        for b in range(1, 6):
            ib = idx[bins[idx] == b]
            if len(ib) < 2: continue
            h = len(ib) // 2; f = r.permutation(len(ib)); a, c = ib[f[:h]], ib[f[h:]]
            for tr, te in ((a, c), (c, a)):
                got.append(A[int(A[:, tr].mean(1).argmax()), te])
        out.append(np.concatenate(got).mean() - acc[(BASE, N)][idx].mean())
    return float(np.mean(out) * 100), float(np.percentile(out, 2.5) * 100), float(np.percentile(out, 97.5) * 100)
CO_DIFF = {N: co_ci(BIN_SETS["oracle_128_doc_lap"], N) for N in CO_NS}
print("\nCompute-optimal (bin doc lap) - BoN, CI 95%:", {N: tuple(round(x, 1) for x in v) for N, v in CO_DIFF.items()})

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for name in (MAJ, BASE):
    Ns, v = ser(name); ax.plot(Ns, [x[0] for x in v], marker="o", lw=2, color=C[name], label=name)
for k, col, mk in (("oracle_64_chung (cu)", "#9b9a92", "s"), ("oracle_128_doc_lap", "#1baf7a", "s"), ("predicted_128_doc_lap", "#eda100", "^")):
    ax.plot(CO_NS, CO2[k], marker=mk, lw=2, ls="--" if "pred" in k else "-", color=col, label="CO " + k)
ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS, BUDGETS); ax.set_xlabel("N"); ax.set_ylabel("MATH accuracy (%)")
ax.set_title("Compute-optimal: bin tu mau doc lap vs mau chung", loc="left", fontsize=10); ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_indep_bins.png"); plt.close(fig)

json.dump(dict(n_indep_samples=NB, pass1_indep=float(pass1_B.mean()), corr_pass1=float(np.corrcoef(pass1_B, pass1)[0, 1]),
               corr_pass1_vs_prm=float(np.corrcoef(pass1_B, pred_B)[0, 1]), bin_agree_with_old=agree_new,
               bin_sizes=np.bincount(BIN_SETS["oracle_128_doc_lap"])[1:].tolist(), N=CO_NS, compute_optimal=CO2,
               bins=BIN_ROWS2, co_minus_bon={str(k): v for k, v in CO_DIFF.items()}),
          open(f"{OUT}/curves_indep.json", "w", encoding="utf-8"), ensure_ascii=False, default=js)
log("xong phan doc lap")
