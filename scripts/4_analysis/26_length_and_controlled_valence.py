"""
26_length_and_controlled_valence.py

Response length (paired Wilcoxon tests) and valence regressions adjusted for emotion category (y ~ Voice * Val_z + C(Emotion3)).
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
MODELS = {
    "GPT-4o": ("text_modality_classified.csv", "voice_modality_classified.csv"),
    "Gemini": ("gemini_text_classified.csv", "gemini_voice_classified.csv"),
    "Qwen2.5-Omni": ("qwen_text_classified.csv", "qwen_voice_classified.csv"),
}
MODELS = {m: f for m, f in MODELS.items() if all(Path(x).exists() for x in f)}
print("Models included:", list(MODELS))
MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]


def fp(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


rows = []
for m, (tf, vf) in MODELS.items():
    t = pd.read_csv(tf)[["FileName", "text_response"]]
    v = pd.read_csv(vf)[["FileName", "voice_response"]]
    d = t.merge(v, on="FileName").dropna()
    wt = d["text_response"].astype(str).str.split().str.len().values
    wv = d["voice_response"].astype(str).str.split().str.len().values
    stat, p = wilcoxon(wt, wv)
    rows.append({"model": m, "n_pairs": len(d),
                 "text_median": np.median(wt), "text_IQR": f"{np.percentile(wt,25):.0f}-{np.percentile(wt,75):.0f}",
                 "voice_median": np.median(wv), "voice_IQR": f"{np.percentile(wv,25):.0f}-{np.percentile(wv,75):.0f}",
                 "median_diff_voice_minus_text": np.median(wv - wt),
                 "pct_voice_shorter": 100 * np.mean(wv < wt), "wilcoxon_p": p})
length = pd.DataFrame(rows)
length.to_csv("length_cross_model.csv", index=False)
print("=== A. Response length (words), text vs. voice ===")
out = length.copy()
out["wilcoxon_p"] = out["wilcoxon_p"].map(fp)
print(out.round(1).to_string(index=False))

reg = []
for m, (tf, vf) in MODELS.items():
    keep = ["FileName", "EmoVal", "Emotion3", "strategy_label"]
    t = pd.read_csv(tf)[keep].assign(Voice=0)
    v = pd.read_csv(vf)[keep].assign(Voice=1)
    d = pd.concat([t, v]).dropna()
    ok = d.groupby("FileName")["Voice"].nunique()
    d = d[d["FileName"].isin(ok[ok == 2].index)].copy()
    u = d.drop_duplicates("FileName")["EmoVal"]
    d["Val_z"] = (d["EmoVal"] - u.mean()) / u.std()
    d = d.reset_index(drop=True)
    groups = d["FileName"].astype("category").cat.codes
    for s in MAIN:
        d["y"] = (d["strategy_label"] == s).astype(int)
        ev_t, ev_v = int(d[d.Voice == 0]["y"].sum()), int(d[d.Voice == 1]["y"].sum())
        try:
            fit = smf.glm("y ~ Voice * Val_z + C(Emotion3)", data=d,
                          family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": groups})
        except Exception as e:
            print(f"[{m}/{s}] model fit failed: {e}")
            continue
        ci = fit.conf_int()
        reg.append({"model": m, "strategy": s, "OR_valence_slope": np.exp(fit.params["Val_z"]),
                    "OR_lo": np.exp(ci.loc["Val_z", 0]), "OR_hi": np.exp(ci.loc["Val_z", 1]),
                    "p": fit.pvalues["Val_z"], "p_bonf_x5": min(1, fit.pvalues["Val_z"] * 5),
                    "sparse": min(ev_t, ev_v) < 10})
ctrl = pd.DataFrame(reg)
ctrl.to_csv("valence_controlled_cross_model.csv", index=False)
print("\n=== B. OR per 1 SD increase in valence after adjusting for Emotion3 (slope with text input) ===")
o = ctrl.copy()
for c in ["OR_valence_slope", "OR_lo", "OR_hi"]:
    o[c] = o[c].round(2)
o["p"] = o["p"].map(lambda x: "" if pd.isna(x) else fp(x))
o["p_bonf_x5"] = o["p_bonf_x5"].map(fp)
print(o.to_string(index=False))
print("\nSaved: length_cross_model.csv, valence_controlled_cross_model.csv")