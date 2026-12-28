"""
23v2_valence_paper_fig.py

Valence regression for each model and main strategy (y ~ Voice * Val_z, logit, cluster-robust SEs by utterance, Bonferroni x5), confidence-based robustness check, and the predicted-share figure used in the paper (Fig. 4).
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
from scipy.stats import binomtest, chi2

warnings.filterwarnings("ignore")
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
SHORT = {"Affirmation and Reassurance": "Affirmation", "Reflection of feelings": "Reflection",
         "Question": "Question", "Providing Suggestions": "Suggestions",
         "Restatement or Paraphrasing": "Restatement"}
COL_T, COL_V = "#3B6FB6", "#E08A2E"


def fp(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


def load_long(tf, vf):
    keep = ["FileName", "EmoVal", "strategy_label", "strategy_confidence"]
    t = pd.read_csv(tf)[keep].assign(Voice=0)
    v = pd.read_csv(vf)[keep].assign(Voice=1)
    d = pd.concat([t, v]).dropna(subset=["strategy_label", "EmoVal"])
    ok = d.groupby("FileName")["Voice"].nunique()
    d = d[d["FileName"].isin(ok[ok == 2].index)].copy()
    u = d.drop_duplicates("FileName")["EmoVal"]
    d["Val_z"] = (d["EmoVal"] - u.mean()) / u.std()
    return d.reset_index(drop=True), float(u.mean()), float(u.std())


reg_rows, fits, longs = [], {}, {}
for m, (tf, vf) in MODELS.items():
    d, mu, sd = load_long(tf, vf)
    longs[m] = (d, mu, sd)
    groups = d["FileName"].astype("category").cat.codes
    for s in MAIN:
        d["y"] = (d["strategy_label"] == s).astype(int)
        ev_t, ev_v = int(d[d.Voice == 0]["y"].sum()), int(d[d.Voice == 1]["y"].sum())
        try:
            fit = smf.glm("y ~ Voice * Val_z", data=d, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
        except Exception as e:
            print(f"[{m}/{s}] model fit failed: {e}")
            continue
        fits[(m, s)] = fit
        ci = fit.conf_int()
        for term in ["Voice", "Val_z", "Voice:Val_z"]:
            reg_rows.append({"model": m, "strategy": s, "term": term,
                             "coef": fit.params[term], "OR": np.exp(fit.params[term]),
                             "OR_lo": np.exp(ci.loc[term, 0]), "OR_hi": np.exp(ci.loc[term, 1]),
                             "p": fit.pvalues[term], "p_bonf_x5": min(1, fit.pvalues[term] * 5),
                             "events_text": ev_t, "events_voice": ev_v,
                             "sparse": min(ev_t, ev_v) < 10})
reg = pd.DataFrame(reg_rows)
reg.to_csv("valence_cross_model.csv", index=False)
print("\n=== A. Valence regression (Val_z = standardised valence, higher = more positive; OR per 1 SD increase) ===")
show = reg.copy()
for c in ["OR", "OR_lo", "OR_hi"]:
    show[c] = show[c].round(2)
show["p"] = show["p"].map(fp)
show["p_bonf_x5"] = show["p_bonf_x5"].map(fp)
print(show[["model", "strategy", "term", "OR", "OR_lo", "OR_hi", "p", "p_bonf_x5", "sparse"]]
      .to_string(index=False))

plot_s = [s for s in MAIN if s != "Restatement or Paraphrasing"]
fig, axes = plt.subplots(len(MODELS), len(plot_s), figsize=(13, 2.8 * len(MODELS)), sharex="row", squeeze=False)
for i, m in enumerate(MODELS):
    d, mu, sd = longs[m]
    zs = np.linspace(*np.percentile(d["Val_z"], [5, 95]), 40)
    for j, s in enumerate(plot_s):
        ax = axes[i, j]
        fit = fits.get((m, s))
        if fit is not None:
            for vv, col, lab in [(0, COL_T, "Text"), (1, COL_V, "Voice")]:
                nd = pd.DataFrame({"Voice": vv, "Val_z": zs})
                pr = fit.get_prediction(nd).summary_frame()
                x = mu + zs * sd
                ax.plot(x, 100 * pr["mean"], color=col, label=lab)
                ax.fill_between(x, 100 * pr["mean_ci_lower"], 100 * pr["mean_ci_upper"],
                                color=col, alpha=0.15)
        ax.set_title(f"{m}: {SHORT[s]}", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10)
        if j == 0:
            ax.set_ylabel("Predicted share (%)", fontsize=11)
        if i == len(MODELS) - 1:
            ax.set_xlabel("Valence (1 = negative, 7 = positive)", fontsize=11)
axes[0, 0].legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig("plots/fig14_valence_curves_by_model_paper.png", dpi=300)


def stuart_maxwell(t, v):
    cats = MAIN + ["Other"]
    tt, vv = t.where(t.isin(MAIN), "Other"), v.where(v.isin(MAIN), "Other")
    tab = pd.crosstab(tt, vv).reindex(index=cats, columns=cats, fill_value=0).values.astype(float)
    k = len(cats)
    dd = (tab.sum(1) - tab.sum(0))[:-1]
    S = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            S[a, b] = (tab[a].sum() + tab[:, a].sum() - 2 * tab[a, a]) if a == b else -(tab[a, b] + tab[b, a])
    S = S[:-1, :-1]
    stat = float(dd @ np.linalg.pinv(S) @ dd)
    df = int(np.linalg.matrix_rank(S))
    return stat, df, float(chi2.sf(stat, df))


rob_rows = []
for m, (tf, vf) in MODELS.items():
    t = pd.read_csv(tf)[["FileName", "strategy_label", "strategy_confidence"]]
    v = pd.read_csv(vf)[["FileName", "strategy_label", "strategy_confidence"]]
    d = t.merge(v, on="FileName", suffixes=("_t", "_v")).dropna()
    pooled = np.concatenate([d["strategy_confidence_t"], d["strategy_confidence_v"]])
    for name, share in [("all", 1.0), ("top 50% confidence", 0.5), ("top 33% confidence", 0.33)]:
        thr = -np.inf if share == 1.0 else np.quantile(pooled, 1 - share)
        k = d[(d["strategy_confidence_t"] >= thr) & (d["strategy_confidence_v"] >= thr)]
        n = len(k)
        row = {"model": m, "subset": name, "conf_threshold": None if share == 1.0 else round(float(thr), 3),
               "n_pairs": n}
        if n >= 30:
            st, df, p = stuart_maxwell(k["strategy_label_t"], k["strategy_label_v"])
            row.update({"SM_chi2": round(st, 1), "SM_df": df, "SM_p": p})
            for s in MAIN:
                ty = (k["strategy_label_t"] == s).values
                vy = (k["strategy_label_v"] == s).values
                b, c = int((ty & ~vy).sum()), int((~ty & vy).sum())
                pp = binomtest(min(b, c), b + c, .5).pvalue if b + c else 1.0
                row[f"{SHORT[s]}_shift_pp"] = round(100 * (vy.mean() - ty.mean()), 1)
                row[f"{SHORT[s]}_p_bonf"] = min(1.0, pp * 5)
        rob_rows.append(row)
rob = pd.DataFrame(rob_rows)
rob.to_csv("robustness_cross_model.csv", index=False)
print("\n=== B. Robustness (utterances whose text and voice responses both exceed the confidence threshold) ===")
pr = rob.copy()
for c in [c for c in pr.columns if c.endswith("_p_bonf") or c == "SM_p"]:
    pr[c] = pr[c].map(lambda x: "" if pd.isna(x) else fp(x))
print(pr.to_string(index=False))
print("\nSaved: valence_cross_model.csv, robustness_cross_model.csv, plots/fig14_valence_curves_by_model_paper.png")