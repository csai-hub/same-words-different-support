"""
37_table3_long.py

Build the valence table used in the paper (rows = model x strategy; unadjusted and emotion-adjusted ORs with Bonferroni-adjusted p).
"""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = Path("final_results_v3/tables")
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["GPT-4o", "Gemini", "Qwen2.5-Omni"]
ORDER = ["Question", "Providing Suggestions", "Reflection of feelings",
         "Affirmation and Reassurance", "Restatement or Paraphrasing"]
NAME = {"Reflection of feelings": "Reflection of Feelings"}


def fp(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


def fmt(x):
    if x is None or bool(x.get("sparse", False)) or pd.isna(x["OR"]) or x["OR"] < 0.02 or x["OR"] > 50:
        return "not estimable", "-", False
    return f"{x['OR']:.2f} [{x['OR_lo']:.2f}, {x['OR_hi']:.2f}]", fp(x["p_bonf_x5"]), bool(x["p_bonf_x5"] < .05)


d = pd.read_csv("dimensions_cross_model.csv")
unadj = d[(d.dimension == "Valence") & (d.term == "Dimension (slope in text)")]
ctrl = pd.read_csv("valence_controlled_cross_model.csv").rename(columns={"OR_valence_slope": "OR"})

rows = []   # (is_header, label, cells) ; cells = [(text, sig), ...]
for m in [m for m in MODELS if m in set(unadj.model)]:
    rows.append((True, m, None))
    for s in ORDER:
        xu = unadj[(unadj.model == m) & (unadj.strategy == s)]
        xc = ctrl[(ctrl.model == m) & (ctrl.strategy == s)]
        u_or, u_p, u_sig = fmt(xu.iloc[0] if len(xu) else None)
        c_or, c_p, c_sig = fmt(xc.iloc[0] if len(xc) else None)
        rows.append((False, NAME.get(s, s), [(u_or, u_sig), (u_p, u_sig), (c_or, c_sig), (c_p, c_sig)]))

# CSV
flat = []
for is_h, label, cells in rows:
    if is_h:
        flat.append({"Model / Strategy": label})
    else:
        flat.append({"Model / Strategy": label,
                     "Unadjusted OR [95% CI]": cells[0][0], "Unadjusted p (adj.)": cells[1][0],
                     "Controlling emotion OR [95% CI]": cells[2][0], "Controlling emotion p (adj.)": cells[3][0]})
pd.DataFrame(flat).to_csv(OUT / "T3_valence_effect_long.csv", index=False)

# Word
doc = Document()
doc.styles["Normal"].font.name = "Times New Roman"
doc.styles["Normal"].font.size = Pt(9)
doc.add_paragraph("Table 3. Association between speaker valence and the use of each support strategy under "
                  "text input (odds ratio per 1 SD increase in valence), by model.")
tbl = doc.add_table(rows=2 + len(rows), cols=5)
tbl.style = "Table Grid"
tbl.cell(0, 0).merge(tbl.cell(1, 0)).text = "Model / Strategy"
tbl.cell(0, 1).merge(tbl.cell(0, 2)).text = "Unadjusted"
tbl.cell(0, 3).merge(tbl.cell(0, 4)).text = "Controlling emotion category"
for j, k in enumerate(["OR [95% CI]", "p", "OR [95% CI]", "p"]):
    tbl.cell(1, 1 + j).text = k
for i, (is_h, label, cells) in enumerate(rows):
    r = 2 + i
    if is_h:
        c = tbl.cell(r, 0).merge(tbl.cell(r, 4))
        c.text = label
        for run in c.paragraphs[0].runs:
            run.bold = True
        continue
    tbl.cell(r, 0).text = label
    for j, (txt, sig) in enumerate(cells):
        cell = tbl.cell(r, 1 + j)
        cell.text = txt
        if sig:
            for run in cell.paragraphs[0].runs:
                run.bold = True
for ri, row in enumerate(tbl.rows):
    for ci, cell in enumerate(row.cells):
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(8)
                if ri < 2:
                    run.bold = True
note = ("Note. Logistic regression of each strategy on standardised valence, input modality and their "
        "interaction, with standard errors clustered by utterance. OR is the valence slope under text input. "
        "'Controlling emotion category' adds emotion category (negative, neutral, positive) as a covariate. "
        "p is Bonferroni-corrected across the five strategies; bold = p < .05. 'Not estimable' = fewer than "
        "10 responses with that strategy in at least one condition.")
doc.add_paragraph(note).runs[0].font.size = Pt(8)
doc.save(OUT / "T3_valence_effect_long.docx")
print(pd.DataFrame(flat).to_string(index=False))
print("\nSaved: final_results_v3/tables/T3_valence_effect_long.docx and .csv")
