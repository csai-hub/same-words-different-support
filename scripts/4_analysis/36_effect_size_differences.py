"""
36_effect_size_differences.py

Bootstrap CIs for differences between Cramer's V values, within each model (modality vs. emotion) and between models.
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
CATS = MAIN + ["Rare strategies"]
N_BOOT, SEED = 2000, 42


def cramers_v(a, b, na, nb):
    tab = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    if min(tab.shape) < 2:
        return np.nan
    exp = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
    chi = ((tab - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi / (tab.sum() * (min(tab.shape) - 1))))


data = {}
for m, (tf, vf) in MODELS.items():
    t = pd.read_csv(tf)[["FileName", "Emotion3", "strategy_label"]]
    v = pd.read_csv(vf)[["FileName", "strategy_label"]]
    d = t.merge(v, on="FileName", suffixes=("_t", "_v")).dropna()
    data[m] = d.set_index("FileName")
common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
print("Utterances shared by all three models:", len(common))

emo_levels = sorted(data[list(MODELS)[0]]["Emotion3"].unique())
smap = {s: i for i, s in enumerate(CATS)}
arr = {}
for m, d in data.items():
    d = d.loc[common]
    lab = lambda s: s.where(s.isin(MAIN), "Rare strategies").map(smap).values.astype(int)
    e = d["Emotion3"].map({x: i for i, x in enumerate(emo_levels)}).values.astype(int)
    arr[m] = (lab(d["strategy_label_t"]), lab(d["strategy_label_v"]), e)


def vs(m, idx):
    st, sv, e = arr[m]
    s_all = np.concatenate([st[idx], sv[idx]])
    mod = np.concatenate([np.zeros(len(idx), int), np.ones(len(idx), int)])
    em = np.concatenate([e[idx], e[idx]])
    return cramers_v(mod, s_all, 2, len(CATS)), cramers_v(em, s_all, len(emo_levels), len(CATS))


n = len(common)
full = {m: vs(m, np.arange(n)) for m in MODELS}
rng = np.random.default_rng(SEED)
boot = {m: [] for m in MODELS}
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)
    for m in MODELS:
        boot[m].append(vs(m, idx))
boot = {m: np.array(b) for m, b in boot.items()}

rows = []


def add(comparison, label, est, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    rows.append({"comparison": comparison, "contrast": label, "difference": est,
                 "CI_lo": lo, "CI_hi": hi, "CI_excludes_0": (lo > 0) or (hi < 0)})


for m in MODELS:
    add("within model", f"{m}: modality V - emotion V",
        full[m][0] - full[m][1], boot[m][:, 0] - boot[m][:, 1])
ms = list(MODELS)
for k, name in [(0, "modality"), (1, "emotion")]:
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            a, b = ms[i], ms[j]
            add(f"between models ({name})", f"{name} V: {a} - {b}",
                full[a][k] - full[b][k], boot[a][:, k] - boot[b][:, k])

res = pd.DataFrame(rows)
res.to_csv("effect_size_differences_v3.csv", index=False)
print("\nV by model (modality, emotion):", {m: tuple(round(x, 3) for x in v) for m, v in full.items()})
print("\n=== Difference between two V values with 95% bootstrap CI (CI excluding 0 = the effects differ) ===")
print(res.round(3).to_string(index=False))
print("\nSaved: effect_size_differences_v3.csv")
