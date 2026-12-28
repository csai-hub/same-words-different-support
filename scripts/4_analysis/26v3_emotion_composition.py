"""
26v3_emotion_composition.py

Strategy composition by emotion category (negative, neutral, positive) for the three models.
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
STRATS = ["Question", "Affirmation and Reassurance", "Reflection of feelings",
          "Providing Suggestions", "Restatement or Paraphrasing", "Rare strategies"]
RARE = ["Information", "Others", "Self-disclosure"]
COLORS = dict(zip(STRATS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#9e9e9e"]))
EMOS = ["negative", "neutral", "positive"]

rows = []
data = {}
for m, (tf, vf) in MODELS.items():
    t = pd.read_csv(tf)[["FileName", "Emotion3", "strategy_label"]].assign(Modality="Text")
    v = pd.read_csv(vf)[["FileName", "Emotion3", "strategy_label"]].assign(Modality="Voice")
    d = pd.concat([t, v]).dropna()
    d["S"] = d["strategy_label"].where(~d["strategy_label"].isin(RARE), "Rare strategies")
    data[m] = d
    for mod in ["All", "Text", "Voice"]:
        dd = d if mod == "All" else d[d.Modality == mod]
        for e in EMOS:
            x = dd[dd.Emotion3 == e]
            for s in STRATS:
                rows.append({"model": m, "modality": mod, "emotion": e, "strategy": s,
                             "n_replies": len(x), "n_utterances": x["FileName"].nunique(),
                             "pct": 100 * (x["S"] == s).mean() if len(x) else np.nan})
res = pd.DataFrame(rows)
res.to_csv("emotion_composition_v3.csv", index=False)

piv = res[res.modality == "All"].pivot_table(index=["model", "emotion"], columns="strategy",
                                             values="pct")[STRATS]
print("=== Strategy shares (%) by emotion category, both modalities pooled ===")
print(piv.round(1).to_string())


def stacked(ax, model, modality, show_labels=True):
    r = res[(res.model == model) & (res.modality == modality)]
    left = np.zeros(len(EMOS))
    for s in STRATS:
        vals = np.array([r[(r.emotion == e) & (r.strategy == s)]["pct"].iloc[0] for e in EMOS])
        ax.barh(EMOS, vals, left=left, color=COLORS[s], label=s)
        for i, (v0, l0) in enumerate(zip(vals, left)):
            if v0 >= 7:
                ax.text(l0 + v0 / 2, i, f"{v0:.0f}", ha="center", va="center", color="white", fontsize=8)
        left += vals
    ns = [int(r[(r.emotion == e)]["n_utterances"].iloc[0]) for e in EMOS]
    ax.set_yticks(range(len(EMOS)))
    ax.set_yticklabels([f"{e}\n(n = {n})" for e, n in zip(EMOS, ns)], fontsize=8)
    ax.set_xlim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)


fig, axes = plt.subplots(1, len(MODELS), figsize=(5.5 * len(MODELS), 3.8), sharey=True, squeeze=False)
axes = axes[0]
for ax, m in zip(axes, MODELS):
    stacked(ax, m, "All")
    ax.set_title(m)
    ax.set_xlabel("Share of replies (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("plots/fig17_emotion_composition_v3.png", dpi=200)

fig, axes = plt.subplots(len(MODELS), 2, figsize=(11, 3.2 * len(MODELS)), sharey=True, sharex=True, squeeze=False)
for i, m in enumerate(MODELS):
    for j, mod in enumerate(["Text", "Voice"]):
        stacked(axes[i, j], m, mod)
        axes[i, j].set_title(f"{m}: {mod}", fontsize=10)
        if i == len(MODELS) - 1:
            axes[i, j].set_xlabel("Share of replies (%)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("plots/fig18_emotion_composition_by_modality_v3.png", dpi=200)
print("\nSaved: emotion_composition_v3.csv, fig17, fig18")