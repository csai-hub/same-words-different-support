"""
29_emotion_permutation_test.py

Permutation test (5,000 permutations) of the association between emotion category and strategy selection for each model.
"""
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = {
    "GPT-4o": ("text_modality_classified.csv", "voice_modality_classified.csv"),
    "Gemini": ("gemini_text_classified.csv", "gemini_voice_classified.csv"),
    "Qwen2.5-Omni": ("qwen_text_classified.csv", "qwen_voice_classified.csv"),
}
MODELS = {m: f for m, f in MODELS.items() if all(Path(x).exists() for x in f)}
print("Models included:", list(MODELS))
MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
N_PERM, SEED = 5000, 42


def cramers_v(a, b, na, nb):
    """Same as in script 25v3."""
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
    n, ne = len(d), len(emo.categories)

    strat_levels = MAIN + ["Rare strategies"]
    smap = {s: i for i, s in enumerate(strat_levels)}
    lab_t = d["strategy_label_t"].where(d["strategy_label_t"].isin(MAIN), "Rare strategies")
    lab_v = d["strategy_label_v"].where(d["strategy_label_v"].isin(MAIN), "Rare strategies")
    s_all = np.concatenate([lab_t.map(smap).values, lab_v.map(smap).values]).astype(int)
    ns = len(strat_levels)

    def v_emotion(e_codes):
        return cramers_v(np.concatenate([e_codes, e_codes]), s_all, ne, ns)

    observed = v_emotion(e)
    perm = np.array([v_emotion(rng.permutation(e)) for _ in range(N_PERM)])
    p = (np.sum(perm >= observed) + 1) / (N_PERM + 1)

    p_txt = "< .001" if p < .001 else f"= {p:.3f}".replace("0.", ".")
    print(f"\n== {m} ==")
    print(f"  utterances {n}, responses {2 * n}")
    print(f"  observed V = {observed:.3f}")
    print(f"  permuted V: mean {perm.mean():.3f}, 95th percentile {np.percentile(perm, 95):.3f}, max {perm.max():.3f}")
    print(f"  p {p_txt} (permutation test, {N_PERM} permutations)")
    rows.append({"model": m, "scope": "6 categories", "effect": "Emotion3 x Strategy",
                 "V": observed, "perm_V_mean": perm.mean(),
                 "perm_V_95pct": np.percentile(perm, 95), "perm_V_max": perm.max(),
                 "p_perm": p, "n_perm": N_PERM, "n_utterances": n})

res = pd.DataFrame(rows)
res.to_csv("emotion_permutation_v3.csv", index=False)
print("\nSaved: emotion_permutation_v3.csv")
