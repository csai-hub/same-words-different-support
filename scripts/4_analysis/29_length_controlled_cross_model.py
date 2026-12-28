"""
29_length_controlled_cross_model.py

Length-adjusted models: do the modality and valence effects remain after adding standardised response length as a covariate?
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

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
SCEN = [("Baseline", "y ~ Voice * Val_z"), ("+ length", "y ~ Voice * Val_z + Len_z")]


def fp(p):
    if pd.isna(p):
        return "-"
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


rows = []
for m, (tf, vf) in MODELS.items():
    keep = ["FileName", "EmoVal", "strategy_label"]
    t = pd.read_csv(tf)[keep + ["text_response"]].rename(columns={"text_response": "resp"}).assign(Voice=0)
    v = pd.read_csv(vf)[keep + ["voice_response"]].rename(columns={"voice_response": "resp"}).assign(Voice=1)
    d = pd.concat([t, v]).dropna(subset=["strategy_label", "EmoVal", "resp"])
    ok = d.groupby("FileName")["Voice"].nunique()
    d = d[d["FileName"].isin(ok[ok == 2].index)].reset_index(drop=True)
    u = d.drop_duplicates("FileName")["EmoVal"]
    d["Val_z"] = (d["EmoVal"] - u.mean()) / u.std()
    d["n_words"] = d["resp"].astype(str).str.split().str.len()
    d["Len_z"] = (d["n_words"] - d["n_words"].mean()) / d["n_words"].std()
    groups = d["FileName"].astype("category").cat.codes
    print(f"{m}: {d['FileName'].nunique()} utterances, mean words text {d[d.Voice == 0]['n_words'].mean():.1f} / "
          f"voice {d[d.Voice == 1]['n_words'].mean():.1f}")
    for s in MAIN:
        d["y"] = (d["strategy_label"] == s).astype(int)
        ev_t, ev_v = int(d[d.Voice == 0]["y"].sum()), int(d[d.Voice == 1]["y"].sum())
        sparse = min(ev_t, ev_v) < 10
        for scen, formula in SCEN:
            try:
                fit = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(
                    cov_type="cluster", cov_kwds={"groups": groups})
            except Exception as e:
                print(f"[{m}/{s}/{scen}] model fit failed: {e}")
                continue
            ci = fit.conf_int()
            for term in ["Voice", "Val_z", "Voice:Val_z", "Len_z"]:
                if term not in fit.params.index:
                    continue
                rows.append({"model": m, "scenario": scen, "strategy": s, "term": term,
                             "OR": np.exp(fit.params[term]),
                             "OR_lo": np.exp(ci.loc[term, 0]), "OR_hi": np.exp(ci.loc[term, 1]),
                             "p": fit.pvalues[term], "p_bonf_x5": min(1, fit.pvalues[term] * 5),
                             "events_text": ev_t, "events_voice": ev_v, "sparse": sparse})

res = pd.DataFrame(rows)
res.to_csv("length_controlled_cross_model.csv", index=False)

view = res[res.term.isin(["Voice", "Val_z", "Voice:Val_z"])].copy()
view["cell"] = view.apply(
    lambda r: "not estimable" if r["sparse"] else f"{r['OR']:.2f} (p={fp(r['p_bonf_x5'])})", axis=1)
for term in ["Voice", "Val_z", "Voice:Val_z"]:
    print(f"\n=== {term}: OR (Bonferroni-adjusted p) ===")
    pv = view[view.term == term].pivot_table(index=["model", "strategy"], columns="scenario",
                                             values="cell", aggfunc="first")
    print(pv[[c for c, _ in SCEN if c in pv.columns]].to_string())
print("\nSaved: length_controlled_cross_model.csv")
