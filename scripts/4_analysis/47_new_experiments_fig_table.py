"""
47_new_experiments_fig_table.py

Figure and tables for the additional experiments (Fig. 5 and Supplementary Table S3). Run script 46 first.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from docx import Document
from docx.shared import Pt
from scipy.stats import wilcoxon, binomtest

OUT = Path("final_results_v4")
for sub in ["figures", "tables", "data"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

MODELS = ["GPT-4o", "Gemini", "Qwen2.5-Omni"]
COND = ["text", "text2", "tts", "tts2", "voice", "voice2"]
LABEL = {"text": "Text 1", "text2": "Text 2", "tts": "TTS 1", "tts2": "TTS 2",
         "voice": "Natural 1", "voice2": "Natural 2"}
GROUP = {"text": "Text", "text2": "Text", "tts": "TTS voice", "tts2": "TTS voice",
         "voice": "Natural voice", "voice2": "Natural voice"}
COL = {"Text": "#3B6FB6", "TTS voice": "#1B9E77", "Natural voice": "#E08A2E"}
RUN2 = {"text2", "tts2", "voice2"}
FILES = {
    "GPT-4o": {"text": "text_modality_classified.csv", "text2": "gpt_text_run2_classified.csv",
               "tts": "gpt_tts_voice_classified.csv", "tts2": "gpt_tts_voice_run2_classified.csv",
               "voice": "voice_modality_classified.csv", "voice2": "gpt_voice_run2_classified.csv"},
    "Gemini": {"text": "gemini_text_classified.csv", "text2": "gemini_text_run2_classified.csv",
               "tts": "gemini_tts_voice_classified.csv", "tts2": "gemini_tts_voice_run2_classified.csv",
               "voice": "gemini_voice_classified.csv", "voice2": "gemini_voice_run2_classified.csv"},
    "Qwen2.5-Omni": {"text": "qwen_text_classified.csv", "text2": "qwen_text_run2_classified.csv",
                     "tts": "qwen_tts_voice_classified.csv", "tts2": "qwen_tts_voice_run2_classified.csv",
                     "voice": "qwen_voice_classified.csv", "voice2": "qwen_voice_run2_classified.csv"},
}

for f in ["new_exp_summary.csv", "new_exp_tests.csv", "new_exp_counts.csv"]:
    if not Path(f).exists():
        raise SystemExit(f"Missing {f}: please run 46_new_experiments_analysis.py first")
S = pd.read_csv("new_exp_summary.csv")
T = pd.read_csv("new_exp_tests.csv")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return 100 * (c - h), 100 * (c + h)


DATA = {}
rows = []
for m in MODELS:
    DATA[m] = {}
    for c in COND:
        d = pd.read_csv(FILES[m][c])
        col = "text_response" if "text_response" in d else "voice_response"
        d["n_words_calc"] = d[col].astype(str).str.split().str.len()
        d = d.drop_duplicates("FileName").set_index("FileName")
        DATA[m][c] = d
        n = len(d)
        k = int((d["strategy_label"] == "Question").sum())
        lo, hi = wilson(k, n)
        r = {"model": m, "condition": c, "label": LABEL[c], "N": n, "question_n": k,
             "question_pct": 100 * k / n, "ci_low": lo, "ci_high": hi,
             "median_words": d["n_words_calc"].median()}
        r["reasoning_pct"] = (100 * (d["thought_tokens"].fillna(0) > 0).mean()
                              if (m == "Gemini" and "thought_tokens" in d) else np.nan)
        rows.append(r)
L = pd.DataFrame(rows)
L.to_csv(OUT / "data/TS16_length_reasoning.csv", index=False)

PAIRS = [("text", "text2"), ("tts", "tts2"), ("voice", "voice2"),
         ("text", "voice"), ("text2", "voice2"),
         ("text2", "tts"), ("text2", "tts2"),
         ("tts", "voice"), ("tts2", "voice2")]
trows = []
for m in MODELS:
    for a, b in PAIRS:
        A, B = DATA[m][a], DATA[m][b]
        idx = A.index.intersection(B.index)
        wa, wb = A.loc[idx, "n_words_calc"], B.loc[idx, "n_words_calc"]
        st = wilcoxon(wa, wb)
        r = {"model": m, "comparison": f"{LABEL[a]} vs {LABEL[b]}", "n_pairs": len(idx),
             "median_words_first": wa.median(), "median_words_second": wb.median(),
             "wilcoxon_stat": st.statistic, "wilcoxon_p": st.pvalue}
        if m == "Gemini" and "thought_tokens" in A and "thought_tokens" in B:
            ra = A.loc[idx, "thought_tokens"].fillna(0) > 0
            rb = B.loc[idx, "thought_tokens"].fillna(0) > 0
            bb, cc = int((ra & ~rb).sum()), int((~ra & rb).sum())
            r.update({"reasoning_pct_first": 100 * ra.mean(), "reasoning_pct_second": 100 * rb.mean(),
                      "reasoning_only_first": bb, "reasoning_only_second": cc,
                      "reasoning_mcnemar_p": binomtest(min(bb, cc), bb + cc, 0.5).pvalue if bb + cc else 1.0})
        trows.append(r)
LT = pd.DataFrame(trows)
LT.to_csv(OUT / "data/TS17_length_reasoning_tests.csv", index=False)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
y = np.arange(len(MODELS))[::-1]
off = dict(zip(COND, [0.30, 0.18, 0.06, -0.06, -0.18, -0.30]))
for c in COND:
    sub = L[L.condition == c].set_index("model").loc[MODELS]
    colr = COL[GROUP[c]]
    face = "white" if c in RUN2 else colr
    axes[0].errorbar(sub.question_pct, y + off[c],
                     xerr=[sub.question_pct - sub.ci_low, sub.ci_high - sub.question_pct],
                     fmt="o", ms=4.5, mfc=face, mec=colr, color=colr, elinewidth=1, capsize=0)
    axes[1].plot(sub.median_words, y + off[c], "o", ms=4.5, mfc=face, mec=colr)
axes[0].set_yticks(y); axes[0].set_yticklabels(MODELS)
axes[0].set_xlabel("Responses using the Question strategy (%)")
axes[1].set_xlabel("Median words per response")
axes[0].set_title("(a)", loc="left", fontsize=10); axes[1].set_title("(b)", loc="left", fontsize=10)
for ax in axes:
    ax.grid(axis="x", color="#DDDDDD", lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
handles = [Line2D([], [], marker="o", ls="", color=COL[g], ms=5, label=g) for g in COL] + \
          [Line2D([], [], marker="o", ls="", color="#555555", ms=5, label="Run 1"),
           Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=5, label="Run 2")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "figures/Fig_new_conditions.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "figures/Fig_new_conditions.pdf", bbox_inches="tight")
plt.close(fig)


def fmt_p(p):
    if p < .001:
        return "<.001"
    s3 = f"{p:.3f}"
    if p < .05 and float(s3) >= .05:
        return f"{p:.4f}".lstrip("0")
    return s3.lstrip("0")


def sm(m, comp):
    r = S[(S.model == m) & (S.comparison == comp)].iloc[0]
    return f"{r.SM_chi2:.1f} ({fmt_p(r.SM_p)})"


def q(m, comp):
    r = T[(T.model == m) & (T.comparison == comp) & (T.strategy == "Question")].iloc[0]
    return f"{r.shift_pp:+.1f} ({fmt_p(r.p_bonf_x5)})".replace("+0.0", "0.0")


def two(m, col, c1, c2, fmt):
    sub = L[L.model == m].set_index("condition")
    return f"{fmt(sub.loc[c1, col])} / {fmt(sub.loc[c2, col])}"


GROUPS = [("Text", "text", "text2"), ("TTS voice", "tts", "tts2"), ("Natural voice", "voice", "voice2")]
NOISE = {"Text": "Text run 1 vs Text run 2", "TTS voice": "TTS voice run 1 vs run 2",
         "Natural voice": "Natural voice run 1 vs run 2"}
COMPS = [("Text 2 vs. TTS 1", "Text run 2 vs TTS voice"),
         ("Text 2 vs. TTS 2", "Text run 2 vs TTS run 2"),
         ("TTS 1 vs. Natural 1", "TTS voice vs Natural voice"),
         ("TTS 2 vs. Natural 2", "TTS run 2 vs Natural voice run 2")]
pct = lambda v: f"{v:.1f}"
num = lambda v: f"{v:.0f}"

flat = []
for m in MODELS:
    r = {"Model": m}
    for g, c1, c2 in GROUPS:
        r[f"Question % {g} (run 1 / run 2)"] = two(m, "question_pct", c1, c2, pct)
        r[f"Median words {g} (run 1 / run 2)"] = two(m, "median_words", c1, c2, num)
        if m == "Gemini":
            r[f"Reasoning % {g} (run 1 / run 2)"] = two(m, "reasoning_pct", c1, c2, pct)
        r[f"Noise baseline SM {g}"] = sm(m, NOISE[g])
    for lab, comp in COMPS:
        r[f"SM {lab}"] = sm(m, comp)
        r[f"Question shift {lab}"] = q(m, comp)
    flat.append(r)
pd.DataFrame(flat).to_csv(OUT / "tables/T5_four_conditions.csv", index=False)

doc = Document()
doc.styles["Normal"].font.name = "Times New Roman"
doc.styles["Normal"].font.size = Pt(10)
doc.add_paragraph("TABLE 5. Question strategy use, response length, run-to-run variability, and paired "
                  "comparisons across text, TTS voice, and natural voice input, by model.")
t = doc.add_table(rows=0, cols=5)
t.style = "Table Grid"


def add(vals, italic=False):
    cells = t.add_row().cells
    for j, v in enumerate(vals):
        cells[j].text = v
        if italic and j == 0:
            for p in cells[j].paragraphs:
                for run in p.runs:
                    run.italic = True


add(["A. Descriptive results (run 1 / run 2)", "Text", "TTS voice", "Natural voice", ""])
for m in MODELS:
    add([m, "", "", "", ""], italic=True)
    add(["   Question strategy (%)"] + [two(m, "question_pct", c1, c2, pct) for _, c1, c2 in GROUPS] + [""])
    add(["   Median words"] + [two(m, "median_words", c1, c2, num) for _, c1, c2 in GROUPS] + [""])
    if m == "Gemini":
        add(["   Responses with reasoning (%)"] + [two(m, "reasoning_pct", c1, c2, pct) for _, c1, c2 in GROUPS] + [""])
add(["B. Noise baseline: run 1 vs. run 2, Stuart–Maxwell χ²(5) (p)", "Text", "TTS voice", "Natural voice", ""])
for m in MODELS:
    add([m] + [sm(m, NOISE[g]) for g, _, _ in GROUPS] + [""], italic=True)
add(["C. Paired comparisons"] + [lab for lab, _ in COMPS])
for m in MODELS:
    add([m, "", "", "", ""], italic=True)
    add(["   Stuart–Maxwell χ²(5) (p)"] + [sm(m, comp) for _, comp in COMPS])
    add(["   Question shift, pp (adj. p)"] + [q(m, comp) for _, comp in COMPS])
for row in t.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)
doc.add_paragraph(
    "Note. Each condition was run twice with identical settings. Run 1 of text and natural voice are the original "
    "conditions. Text 2 was collected in the same period as both TTS runs. Question shifts use exact McNemar "
    "tests with Bonferroni correction across the five main strategies. GPT-4o used gpt-4o for text input and "
    "gpt-audio-2025-08-28 for both voice conditions.").runs[0].font.size = Pt(9)
doc.save(OUT / "tables/T5_four_conditions.docx")

shutil.copy("new_exp_summary.csv", OUT / "data/TS13_new_exp_summary.csv")
shutil.copy("new_exp_tests.csv", OUT / "data/TS14_new_exp_tests.csv")
shutil.copy("new_exp_counts.csv", OUT / "data/TS15_new_exp_counts.csv")
(OUT / "README.txt").write_text(
    "Additional experiments: noise baseline (two runs each of text, TTS voice and natural voice) and neutral TTS control condition\n"
    "Generated by: 46_new_experiments_analysis.py -> 47_new_experiments_fig_table.py\n"
    "figures/Fig_new_conditions: (a) share of the Question strategy (Wilson 95% CI, unadjusted), (b) median words; filled = run 1, open = run 2\n"
    "tables/T5_four_conditions: table used in the paper (csv + docx)\n"
    "data/TS13-TS16: all test results, counts by condition, word counts and Gemini reasoning\n"
    "data/TS17: paired Wilcoxon tests for word counts and McNemar tests for Gemini reasoning\n"
    "TTS:ElevenLabs eleven_multilingual_v2,voice Rachel,stability 1.0,style 0\n", encoding="utf-8")

print("Done. Outputs are in", OUT.resolve())
print(L.round(1).to_string(index=False))
print("\nPaired tests for word counts and reasoning:")
print(LT.round(4).to_string(index=False))
