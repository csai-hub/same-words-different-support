"""
46_new_experiments_analysis.py

Analysis of the additional experiments: noise baseline (two runs each of text, TTS voice and natural voice) and the neutral TTS control condition. Same tests as script 21v3.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import cohen_kappa_score

MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
CATS = MAIN + ["Rare strategies"]
FILES = {
    "GPT-4o": {"text": "text_modality_classified.csv", "voice": "voice_modality_classified.csv",
               "text2": "gpt_text_run2_classified.csv", "tts": "gpt_tts_voice_classified.csv",
               "voice2": "gpt_voice_run2_classified.csv", "tts2": "gpt_tts_voice_run2_classified.csv"},
    "Gemini": {"text": "gemini_text_classified.csv", "voice": "gemini_voice_classified.csv",
               "text2": "gemini_text_run2_classified.csv", "tts": "gemini_tts_voice_classified.csv",
               "voice2": "gemini_voice_run2_classified.csv", "tts2": "gemini_tts_voice_run2_classified.csv"},
    "Qwen2.5-Omni": {"text": "qwen_text_classified.csv", "voice": "qwen_voice_classified.csv",
                     "text2": "qwen_text_run2_classified.csv", "tts": "qwen_tts_voice_classified.csv",
                     "voice2": "qwen_voice_run2_classified.csv", "tts2": "qwen_tts_voice_run2_classified.csv"},
}
COMPARISONS = [("text", "text2", "Text run 1 vs Text run 2"),
               ("text", "voice", "Text vs Natural voice"),
               ("text", "tts", "Text vs TTS voice"),
               ("tts", "voice", "TTS voice vs Natural voice"),
               ("text2", "tts", "Text run 2 vs TTS voice"),
               ("text2", "voice", "Text run 2 vs Natural voice"),
               ("voice", "voice2", "Natural voice run 1 vs run 2"),
               ("tts", "tts2", "TTS voice run 1 vs run 2"),
               ("text2", "voice2", "Text run 2 vs Natural voice run 2"),
               ("tts2", "voice2", "TTS run 2 vs Natural voice run 2"),
               ("text2", "tts2", "Text run 2 vs TTS run 2")]


def six(s):
    return s.where(s.isin(MAIN), "Rare strategies")


def load(f):
    d = pd.read_csv(f)[["FileName", "strategy_label"]].dropna().drop_duplicates("FileName")
    return d.set_index("FileName")["strategy_label"]


def stuart_maxwell(a, b):
    tab = pd.crosstab(six(a), six(b)).reindex(index=CATS, columns=CATS, fill_value=0).values.astype(float)
    k = len(CATS)
    d = (tab.sum(1) - tab.sum(0))[:-1]
    S = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            S[i, j] = (tab[i].sum() + tab[:, i].sum() - 2 * tab[i, i]) if i == j else -(tab[i, j] + tab[j, i])
    S = S[:-1, :-1]
    stat = float(d @ np.linalg.pinv(S) @ d)
    df = int(np.linalg.matrix_rank(S))
    return stat, df, float(chi2.sf(stat, df))


counts, tests, summary = [], [], []
for m, fs in FILES.items():
    have = {k: load(f) for k, f in fs.items() if Path(f).exists()}
    print(f"\n##### {m}: available conditions {list(have)}")
    for c, lab in have.items():
        s6 = six(lab)
        for s in CATS:
            counts.append({"model": m, "condition": c, "strategy": s, "n": int((s6 == s).sum()),
                           "pct": 100 * (s6 == s).mean(), "N": len(s6)})
    for a, b, name in COMPARISONS:
        if a not in have or b not in have:
            continue
        idx = have[a].index.intersection(have[b].index)
        A, B = have[a].loc[idx], have[b].loc[idx]
        st, df, p = stuart_maxwell(A, B)
        A6, B6 = six(A), six(B)
        shifts = {}
        for s in MAIN:
            ay, by = (A6 == s).values, (B6 == s).values
            bb, cc = int((ay & ~by).sum()), int((~ay & by).sum())
            pm = binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0
            sh = 100 * (by.mean() - ay.mean())
            shifts[s] = sh
            tests.append({"model": m, "comparison": name, "strategy": s,
                          "pct_first": 100 * ay.mean(), "pct_second": 100 * by.mean(), "shift_pp": sh,
                          "only_first": bb, "only_second": cc, "p": pm, "p_bonf_x5": min(1.0, pm * 5)})
        summary.append({"model": m, "comparison": name, "n_pairs": len(idx),
                        "SM_chi2": st, "SM_df": df, "SM_p": p,
                        "same_label_pct": 100 * (A6.values == B6.values).mean(),
                        "kappa_6cat": cohen_kappa_score(A6, B6),
                        "max_abs_shift_pp": max(abs(v) for v in shifts.values()),
                        "Question_shift_pp": shifts["Question"]})

pd.DataFrame(counts).to_csv("new_exp_counts.csv", index=False)
pd.DataFrame(tests).to_csv("new_exp_tests.csv", index=False)
S = pd.DataFrame(summary)
S.to_csv("new_exp_summary.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== Summary ===")
print(S.round(3).to_string(index=False))
T = pd.DataFrame(tests)
if len(T):
    print("\n=== Each strategy (Bonferroni-adjusted p) ===")
    print(T[["model", "comparison", "strategy", "pct_first", "pct_second", "shift_pp", "p_bonf_x5"]]
          .round(3).to_string(index=False))
