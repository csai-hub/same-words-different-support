"""
24_three_dimensions.py

Separate logistic regressions for valence, arousal and dominance (y ~ Voice * Dim_z, cluster-robust SEs by utterance, Bonferroni x5) for each model.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

warnings.filterwarnings("ignore")
Path("plots").mkdir(exist_ok=True)

MODELS = {
    "GPT-4o": ("text_modality_classified.csv", "voice_modality_classified.csv"),
    "Gemini": ("gemini_text_classified.csv", "gemini_voice_classified.csv"),
    "Qwen2.5-Omni": ("qwen_text_classified.csv", "qwen_voice_classified.csv"),
}
MODELS = {m: f for m, f in MODELS.items() if all(Path(x).exists() for x in f)}
print("Models included:", list(MODELS))
DIMS = {"Valence": "EmoVal", "Arousal": "EmoAct", "Dominance": "EmoDom"}
MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
SHORT = {"Affirmation and Reassurance": "Affirmation", "Reflection of feelings": "Reflection",
         "Question": "Question", "Providing Suggestions": "Suggestions",
         "Restatement or Paraphrasing": "Restatement"}
COL_M = {"GPT-4o": "#4D4D4D", "Gemini": "#2A9D8F", "Qwen2.5-Omni": "#C0504D"}


def fp(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


def load_long(tf, vf):
    keep = ["FileName", "strategy_label"] + list(DIMS.values())
    t = pd.read_csv(tf)[keep].assign(Voice=0)
    v = pd.read_csv(vf)[keep].assign(Voice=1)
    d = pd.concat([t, v]).dropna()
    ok = d.groupby("FileName")["Voice"].nunique()
    d = d[d["FileName"].isin(ok[ok == 2].index)].copy()
    u = d.drop_duplicates("FileName")
    for col in DIMS.values():
        d[col + "_z"] = (d[col] - u[col].mean()) / u[col].std()
    return d.reset_index(drop=True)


rows = []
for m, (tf, vf) in MODELS.items():
    d = load_long(tf, vf)
    groups = d["FileName"].astype("category").cat.codes
    for dim, col in DIMS.items():
        for s in MAIN:
            d["y"] = (d["strategy_label"] == s).astype(int)
            ev_t, ev_v = int(d[d.Voice == 0]["y"].sum()), int(d[d.Voice == 1]["y"].sum())
            try:
                fit = smf.glm(f"y ~ Voice * {col}_z", data=d, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": groups})
            except Exception as e:
                print(f"[{m}/{dim}/{s}] model fit failed: {e}")
                continue
            ci = fit.conf_int()
            for term_name, term in [("Dimension (slope in text)", f"{col}_z"),
                                    ("Voice x Dimension", f"Voice:{col}_z")]:
                rows.append({"model": m, "dimension": dim, "strategy": s, "term": term_name,
                             "OR": np.exp(fit.params[term]),
                             "OR_lo": np.exp(ci.loc[term, 0]), "OR_hi": np.exp(ci.loc[term, 1]),
                             "p": fit.pvalues[term], "p_bonf_x5": min(1, fit.pvalues[term] * 5),
                             "sparse": min(ev_t, ev_v) < 10})
res = pd.DataFrame(rows)
res.to_csv("dimensions_cross_model.csv", index=False)

show = res.copy()
for c in ["OR", "OR_lo", "OR_hi"]:
    show[c] = show[c].round(2)
show["p"] = show["p"].map(fp)
show["p_bonf_x5"] = show["p_bonf_x5"].map(fp)
print("=== Three dimensions (OR per 1 SD increase; 'Dimension' row = slope with text input, 'Voice x Dimension' row = difference between voice and text slopes) ===")
print(show.to_string(index=False))
sig = res[(res["p_bonf_x5"] < .05)]
print("\n=== Terms significant after Bonferroni correction ===")
print(sig[["model", "dimension", "strategy", "term", "OR", "p_bonf_x5"]].round(3).to_string(index=False)
      if len(sig) else "None")

PLOT_S = [s for s in MAIN if s != "Restatement or Paraphrasing"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
y = np.arange(len(PLOT_S))
for ax, dim in zip(axes, DIMS):
    for k, m in enumerate(MODELS):
        r = res[(res.model == m) & (res.dimension == dim) &
                (res.term == "Dimension (slope in text)")].set_index("strategy").reindex(PLOT_S)
        off = (k - (len(MODELS) - 1) / 2) * 0.25
        ax.errorbar(r["OR"], y + off, xerr=[r["OR"] - r["OR_lo"], r["OR_hi"] - r["OR"]],
                    fmt="o", color=COL_M[m], capsize=3, label=m)
    ax.axvline(1, color="grey", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.35, 3)
    ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(dim)
    ax.set_xlabel("Odds ratio per 1 SD (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(y)
axes[0].set_yticklabels([SHORT[s] for s in PLOT_S])
axes[0].invert_yaxis()
axes[-1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("plots/fig15_dimensions_forest.png", dpi=200)
print("\nSaved: dimensions_cross_model.csv, plots/fig15_dimensions_forest.png")
