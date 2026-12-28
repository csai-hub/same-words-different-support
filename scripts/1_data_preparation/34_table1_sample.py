"""
34_table1_sample.py

Sample description by emotion group: counts, VAD means (SD), topic distribution and speakers.
"""
import glob
import pandas as pd

d = pd.read_csv("text_modality_results.csv")
print("Utterances:", len(d))
EMOS = ["negative", "neutral", "positive"]

# ---- VAD ----
rows = []
for e in EMOS + ["all"]:
    x = d if e == "all" else d[d["Emotion3"] == e]
    r = {"emotion": e, "n": len(x)}
    for col, name in [("EmoVal", "valence"), ("EmoAct", "arousal"), ("EmoDom", "dominance")]:
        r[name] = f"{x[col].mean():.2f} ({x[col].std():.2f})"
    named = x[x["SpkrID"].astype(str) != "Unknown"]
    r["unique named speakers"] = named["SpkrID"].nunique()
    r["Unknown speaker (n)"] = int((x["SpkrID"].astype(str) == "Unknown").sum())
    rows.append(r)
t1 = pd.DataFrame(rows)
t1.to_csv("table1_sample_v3.csv", index=False)
print("\n=== By emotion group: count, VAD mean (SD), speakers ===")
print(t1.to_string(index=False))

ct = pd.crosstab(d["topic_tag"], d["Emotion3"]).reindex(columns=EMOS, fill_value=0)
ct["all"] = ct.sum(axis=1)
pct = (ct / ct.sum() * 100).round(1)
topics = ct.astype(str) + " (" + pct.astype(str) + "%)"
topics.to_csv("table1_topics_v3.csv")
print("\n=== Topic distribution: count (percentage within emotion group) ===")
print(topics.to_string())

hits = []
for p in ["labels_consensus.csv", "../labels_consensus.csv", "../*/labels_consensus.csv",
          "../*/*/labels_consensus.csv", "../../*/labels_consensus.csv"]:
    hits += glob.glob(p)
if hits:
    lab = pd.read_csv(hits[0])
    n_all, n_x = len(lab), int((lab["EmoClass"] == "X").sum())
    print(f"\n=== Full corpus ({hits[0]}) ===")
    print(f"Labelled utterances: {n_all}; No agreement (X): {n_x}; after excluding X: {n_all - n_x}")
else:
    print("\nlabels_consensus.csv not found, so the count after excluding X was not computed. Please set its path in the script.")
print("\nSaved: table1_sample_v3.csv, table1_topics_v3.csv")
