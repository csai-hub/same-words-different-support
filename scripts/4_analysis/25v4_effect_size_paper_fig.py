"""
25v4_effect_size_paper_fig.py

Cramer's V for input modality x strategy and emotion category x strategy (six categories), with utterance-level bootstrap CIs, and the effect size figure used in the paper (Fig. 3).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Path("plots").mkdir(exist_ok=True)
MODELS = {
    "GPT-4o": ("text_modality_classified.csv", "voice_modality_classified.csv"),
    "Gemini": ("gemini_text_classified.csv", "gemini_voice_classified.csv"),
    "Qwen2.5-Omni": ("qwen_text_classified.csv", "qwen_voice_classified.csv"),
}
MODELS = {m: f for m, f in MODELS.items() if all(Path(x).exists() for x in f)}
print("Models included:", list(MODELS))
MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
N_BOOT, SEED = 2000, 42
COL_M = {"GPT-4o": "#4D4D4D", "Gemini": "#2A9D8F", "Qwen2.5-Omni": "#C0504D"}


def cramers_v(a, b, na, nb):
    """a and b are integer-coded arrays; na and nb are the numbers of categories."""
    tab = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    if min(tab.shape) < 2:
        return np.nan
    exp = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
    chi = ((tab - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi / (tab.sum() * (min(tab.shape) - 1))))


rng = np.random.default_rng(SEED)
rows = []
for m, (tf, vf) in MODELS.items():
    t = pd.read_csv(tf)[["FileName", "Emotion3", "strategy_label"]]
    v = pd.read_csv(vf)[["FileName", "strategy_label"]]
    d = t.merge(v, on="FileName", suffixes=("_t", "_v")).dropna()
    emo = pd.Categorical(d["Emotion3"])
    e = emo.codes.astype(int)
    n = len(d)
    for scope, keep in [("6 categories", "six"), ("all strategies", None), ("5 main strategies", MAIN)]:
        if keep == "six":
            strat_levels = MAIN + ["Rare strategies"]
            lab_t = d["strategy_label_t"].where(d["strategy_label_t"].isin(MAIN), "Rare strategies")
            lab_v = d["strategy_label_v"].where(d["strategy_label_v"].isin(MAIN), "Rare strategies")
        else:
            strat_levels = sorted(set(d["strategy_label_t"]) | set(d["strategy_label_v"])) if keep is None else keep
            lab_t, lab_v = d["strategy_label_t"], d["strategy_label_v"]
        smap = {s: i for i, s in enumerate(strat_levels)}
        st = lab_t.map(smap).values
        sv = lab_v.map(smap).values
        ns, ne = len(strat_levels), len(emo.categories)

        def stats(idx):
            s_all = np.concatenate([st[idx], sv[idx]])
            mod = np.concatenate([np.zeros(len(idx), int), np.ones(len(idx), int)])
            em = np.concatenate([e[idx], e[idx]])
            ok = ~np.isnan(s_all)
            s_all = s_all[ok].astype(int)
            return (cramers_v(mod[ok], s_all, 2, ns), cramers_v(em[ok], s_all, ne, ns), int(ok.sum()))

        full = stats(np.arange(n))
        boot = np.array([stats(rng.integers(0, n, n))[:2] for _ in range(N_BOOT)])
        for j, k in enumerate(["Modality x Strategy", "Emotion3 x Strategy"]):
            lo, hi = np.nanpercentile(boot[:, j], [2.5, 97.5])
            rows.append({"model": m, "scope": scope, "effect": k, "V": full[j],
                         "CI_lo": lo, "CI_hi": hi, "n_rows": full[2]})
res = pd.DataFrame(rows)
res.to_csv("effect_size_cross_model_v3.csv", index=False)
print(res.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 1, figsize=(5.5, 3.6), squeeze=False)
axes = axes[0]
for ax, scope in zip(axes, ["6 categories"]):
    y = np.arange(2)
    for k, m in enumerate(MODELS):
        r = res[(res.model == m) & (res.scope == scope)].set_index("effect").reindex(
            ["Modality x Strategy", "Emotion3 x Strategy"])
        off = (k - (len(MODELS) - 1) / 2) * 0.25
        ax.errorbar(r["V"], y + off, xerr=[np.maximum(r["V"] - r["CI_lo"], 0), np.maximum(r["CI_hi"] - r["V"], 0)],
                    fmt="o", color=COL_M[m], capsize=3, label=m)
    ax.set_yticks(y)
    ax.set_yticklabels(["Modality", "Emotion (3 levels)"])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Cramér's V (95% bootstrap CI)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("plots/fig16_effect_size_by_model_v3_paper.png", dpi=300)
print("\nSaved: effect_size_cross_model_v3.csv, plots/fig16_effect_size_by_model_v3_paper.png")