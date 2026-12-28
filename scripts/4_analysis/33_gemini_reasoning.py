"""
33_gemini_reasoning.py

Gemini reasoning with text vs. voice input: reasoning token counts (Wilcoxon) and share of responses with any reasoning (exact McNemar).
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

t = pd.read_csv("gemini_text_results.csv")[["FileName", "thought_tokens"]].rename(columns={"thought_tokens": "t"})
v = pd.read_csv("gemini_voice_results.csv")[["FileName", "thought_tokens"]].rename(columns={"thought_tokens": "v"})
d = t.merge(v, on="FileName", how="inner")
d[["t", "v"]] = d[["t", "v"]].fillna(0).astype(float)
n = len(d)
print(f"Paired utterances: {n}")

w = wilcoxon(d["t"], d["v"])
tt, vv = d["t"] > 0, d["v"] > 0
b, c = int((tt & ~vv).sum()), int((~tt & vv).sum())
p_mc = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0

rows = [
    {"measure": "reasoning tokens, median", "text": d["t"].median(), "voice": d["v"].median(),
     "test": "Wilcoxon signed-rank", "statistic": w.statistic, "p": w.pvalue},
    {"measure": "reasoning tokens, mean", "text": d["t"].mean(), "voice": d["v"].mean(),
     "test": "", "statistic": np.nan, "p": np.nan},
    {"measure": "reasoning tokens, IQR",
     "text": f"{d['t'].quantile(.25):.0f}-{d['t'].quantile(.75):.0f}",
     "voice": f"{d['v'].quantile(.25):.0f}-{d['v'].quantile(.75):.0f}",
     "test": "", "statistic": np.nan, "p": np.nan},
    {"measure": "responses with reasoning (%)", "text": 100 * tt.mean(), "voice": 100 * vv.mean(),
     "test": f"McNemar exact (text only = {b}, voice only = {c})", "statistic": np.nan, "p": p_mc},
]
res = pd.DataFrame(rows)
res.to_csv("gemini_reasoning_v3.csv", index=False)
print(res.to_string(index=False))
print("\nSaved: gemini_reasoning_v3.csv")
