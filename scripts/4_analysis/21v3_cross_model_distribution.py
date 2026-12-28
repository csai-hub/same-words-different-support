"""
21v3_cross_model_distribution.py

Strategy distributions for the three models and paired tests between text and voice input (Stuart-Maxwell test; exact McNemar tests with Bonferroni correction across five strategies; bootstrap CIs for each change).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, chi2

MODELS = {
    "GPT-4o": ("text_modality_classified.csv", "voice_modality_classified.csv"),
    "Gemini": ("gemini_text_classified.csv", "gemini_voice_classified.csv"),
    "Qwen2.5-Omni": ("qwen_text_classified.csv", "qwen_voice_classified.csv"),
}
MODELS = {m: f for m, f in MODELS.items() if all(Path(x).exists() for x in f)}
print("Models included:", list(MODELS))
MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
RARE = ["Information", "Others", "Self-disclosure"]
ALL8 = MAIN + RARE
SHORT = {"Affirmation and Reassurance": "Affirmation",
         "Reflection of feelings": "Reflection",
         "Question": "Question",
         "Providing Suggestions": "Suggestions",
         "Restatement or Paraphrasing": "Restatement"}
COL_T, COL_V = "#3B6FB6", "#E08A2E"
COL_M = {"GPT-4o": "#4D4D4D", "Gemini": "#2A9D8F", "Qwen2.5-Omni": "#C0504D"}
N_BOOT, SEED = 5000, 42
Path("plots").mkdir(exist_ok=True)


def load_pair(tf, vf):
    t = pd.read_csv(tf)[["FileName", "strategy_label"]].rename(columns={"strategy_label": "t"})
    v = pd.read_csv(vf)[["FileName", "strategy_label"]].rename(columns={"strategy_label": "v"})
    d = t.merge(v, on="FileName", how="inner").dropna()
    return d.reset_index(drop=True)


def stuart_maxwell(t, v):
    cats = MAIN + ["Rare strategies"]
    tt = t.where(t.isin(MAIN), "Rare strategies")
    vv = v.where(v.isin(MAIN), "Rare strategies")
    tab = pd.crosstab(tt, vv).reindex(index=cats, columns=cats, fill_value=0).values.astype(float)
    k = len(cats)
    d = (tab.sum(1) - tab.sum(0))[:-1]
    S = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            S[i, j] = (tab[i].sum() + tab[:, i].sum() - 2 * tab[i, i]) if i == j else -(tab[i, j] + tab[j, i])
    S = S[:-1, :-1]
    stat = float(d @ np.linalg.pinv(S) @ d)
    df = int(np.linalg.matrix_rank(S))
    return stat, df, float(chi2.sf(stat, df))


counts_rows, test_rows, shift = [], [], {}
data = {}
rng = np.random.default_rng(SEED)

for m, (tf, vf) in MODELS.items():
    d = load_pair(tf, vf)
    data[m] = d
    n = len(d)
    print(f"{m}: paired utterances {n}")
    shift[m] = {}
    for s in ALL8:
        ty, vy = (d["t"] == s).values.astype(int), (d["v"] == s).values.astype(int)
        counts_rows.append({"model": m, "strategy": s, "text_n": ty.sum(), "voice_n": vy.sum(),
                            "text_pct": 100 * ty.mean(), "voice_pct": 100 * vy.mean(),
                            "shift_pp": 100 * (vy.mean() - ty.mean())})
        if s in MAIN:
            b = int(((ty == 1) & (vy == 0)).sum())
            c = int(((ty == 0) & (vy == 1)).sum())
            p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
            test_rows.append({"model": m, "test": "McNemar exact", "strategy": s,
                              "text_only": b, "voice_only": c, "p": p,
                              "p_bonferroni_x5": min(1.0, p * 5)})
            diff = vy - ty
            idx = rng.integers(0, n, size=(N_BOOT, n))
            bm = 100 * diff[idx].mean(1)
            shift[m][s] = (100 * diff.mean(), *np.percentile(bm, [2.5, 97.5]))
    st, df, p = stuart_maxwell(d["t"], d["v"])
    test_rows.append({"model": m, "test": "Stuart-Maxwell (5 main + Rare strategies)", "strategy": "overall",
                      "text_only": np.nan, "voice_only": np.nan, "chi2": st, "df": df,
                      "p": p, "p_bonferroni_x5": np.nan})

counts = pd.DataFrame(counts_rows)
tests = pd.DataFrame(test_rows)
counts.to_csv("cross_model_counts_v3.csv", index=False)
tests.to_csv("cross_model_tests_v3.csv", index=False)
ci_rows = [{"model": m, "strategy": s, "shift_pp": v[0], "CI_lo": v[1], "CI_hi": v[2]}
           for m in shift for s, v in shift[m].items()]
pd.DataFrame(ci_rows).to_csv("cross_model_shift_ci_v3.csv", index=False)
print("\nChange in each strategy with 95% bootstrap CI (unadjusted):")
print(pd.DataFrame(ci_rows).round(1).to_string(index=False))
print("\n", counts.round(1).to_string(index=False))
print("\n", tests.round(4).to_string(index=False))

fig, axes = plt.subplots(1, len(MODELS), figsize=(5.5 * len(MODELS), 4.6), sharey=True, squeeze=False)
axes = axes[0]
x = np.arange(len(MAIN) + 1)
labels = [SHORT[s] for s in MAIN] + ["Rare strategies"]
for ax, m in zip(axes, MODELS):
    c = counts[counts.model == m].set_index("strategy")
    tp = [c.loc[s, "text_pct"] for s in MAIN] + [c.loc[RARE, "text_pct"].sum()]
    vp = [c.loc[s, "voice_pct"] for s in MAIN] + [c.loc[RARE, "voice_pct"].sum()]
    ax.bar(x - 0.2, tp, 0.4, color=COL_T, label="Text")
    ax.bar(x + 0.2, vp, 0.4, color=COL_V, label="Voice")
    for i in range(len(x)):
        ax.text(x[i] - 0.2, tp[i] + 0.5, f"{tp[i]:.0f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, vp[i] + 0.5, f"{vp[i]:.0f}", ha="center", fontsize=8)
    ax.set_title(f"{m} (n = {len(data[m])})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Share of responses (%)")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("plots/fig12_distribution_by_model_v3.png", dpi=200)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(MAIN))
for k, m in enumerate(MODELS):
    off = (k - (len(MODELS) - 1) / 2) * 0.25
    est = np.array([shift[m][s][0] for s in MAIN])
    lo = np.array([shift[m][s][1] for s in MAIN])
    hi = np.array([shift[m][s][2] for s in MAIN])
    ax.errorbar(est, y + off, xerr=[est - lo, hi - est], fmt="o", color=COL_M[m],
                capsize=3, label=m)
ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.set_yticks(y)
ax.set_yticklabels([SHORT[s] for s in MAIN])
ax.invert_yaxis()
ax.set_xlabel("Voice minus text (percentage points, 95% bootstrap CI)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("plots/fig13_shift_by_model_v3.png", dpi=200)
print("\nSaved fig12 and fig13")