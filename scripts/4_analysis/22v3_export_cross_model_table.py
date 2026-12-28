"""
22v3_export_cross_model_table.py

Export the cross-model strategy share table used in the paper (Word and CSV).
"""
import pandas as pd
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

counts = pd.read_csv("cross_model_counts_v3.csv")
tests = pd.read_csv("cross_model_tests_v3.csv")
models = list(dict.fromkeys(counts["model"]))

MAIN = ["Affirmation and Reassurance", "Reflection of feelings", "Question",
        "Providing Suggestions", "Restatement or Paraphrasing"]
RARE = ["Information", "Others", "Self-disclosure"]


def fp(p):
    if pd.isna(p):
        return ""
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


rows = []
for s in MAIN + ["Rare strategies"]:
    r = {"Strategy": s}
    for m in models:
        c = counts[counts.model == m].set_index("strategy")
        if s == "Rare strategies":
            t, v = c.loc[RARE, "text_pct"].sum(), c.loc[RARE, "voice_pct"].sum()
            padj = float("nan")
        else:
            t, v = c.loc[s, "text_pct"], c.loc[s, "voice_pct"]
            tt = tests[(tests.model == m) & (tests.strategy == s)]
            padj = tt["p_bonferroni_x5"].iloc[0]
        r[(m, "Text %")] = f"{t:.1f}"
        r[(m, "Voice %")] = f"{v:.1f}"
        r[(m, "Shift (pp)")] = f"{v - t:+.1f}"
        r[(m, "p (adj.)")] = fp(padj) if s != "Rare strategies" else "-"
        r[(m, "_sig")] = (not pd.isna(padj)) and padj < .05
    rows.append(r)

flat = []
for r in rows:
    f = {"Strategy": r["Strategy"]}
    for m in models:
        for k in ["Text %", "Voice %", "Shift (pp)", "p (adj.)"]:
            f[f"{m} | {k}"] = r[(m, k)]
    flat.append(f)
pd.DataFrame(flat).to_csv("paper_table2_cross_model_v3.csv", index=False)

sm = []
for m in models:
    t = tests[(tests.model == m) & (tests.test.str.startswith("Stuart"))].iloc[0]
    sm.append(f"{m}: χ²({int(t['df'])}) = {t['chi2']:.1f}, p {('< .001' if t['p'] < .001 else '= ' + fp(t['p']))}")

# Word
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10)
doc.add_paragraph("Table 2. Strategy distribution under text and voice input, by model (percent of "
                  "responses; n = 597 paired utterances per model).")
ncol = 1 + 4 * len(models)
tbl = doc.add_table(rows=2 + len(rows), cols=ncol)
tbl.style = "Table Grid"
tbl.cell(0, 0).merge(tbl.cell(1, 0)).text = "Strategy"
for i, m in enumerate(models):
    a = tbl.cell(0, 1 + 4 * i).merge(tbl.cell(0, 4 + 4 * i))
    a.text = m
    for j, k in enumerate(["Text %", "Voice %", "Shift (pp)", "p (adj.)"]):
        tbl.cell(1, 1 + 4 * i + j).text = k
for ri, r in enumerate(rows):
    tbl.cell(2 + ri, 0).text = r["Strategy"]
    for i, m in enumerate(models):
        for j, k in enumerate(["Text %", "Voice %", "Shift (pp)", "p (adj.)"]):
            cell = tbl.cell(2 + ri, 1 + 4 * i + j)
            cell.text = r[(m, k)]
            if r[(m, "_sig")] and k in ("Shift (pp)", "p (adj.)"):
                for run in cell.paragraphs[0].runs:
                    run.bold = True
for row in tbl.rows:
    for ci, cell in enumerate(row.cells):
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(9)
for c in tbl.rows[0].cells + tbl.rows[1].cells:
    for p in c.paragraphs:
        for run in p.runs:
            run.bold = True
note = ("Note. Shift = voice minus text, in percentage points. p (adj.) = exact McNemar test on paired "
        "responses, Bonferroni-corrected across the five main strategies; bold = adjusted p < .05. "
        "Rare strategies combines Information, Others and Self-disclosure (too few responses to test "
        "separately). Overall change in distribution (Stuart-Maxwell test, five main strategies plus "
        "Rare strategies): " + "; ".join(sm) + ".")
doc.add_paragraph(note).runs[0].font.size = Pt(9)
doc.save("paper_table2_cross_model_v3.docx")
print("Saved paper_table2_cross_model_v3.docx and .csv")
print(pd.DataFrame(flat).to_string(index=False))
print(note)