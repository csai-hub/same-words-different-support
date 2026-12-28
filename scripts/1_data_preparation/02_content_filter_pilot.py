"""
02_content_filter_pilot.py

Merge labels with transcripts and apply a keyword pre-screen for personal emotional disclosure, sharing or help-seeking content.
"""

import pandas as pd
import re
from pathlib import Path

DATA_DIR = Path("..")
LABELS_PATH = DATA_DIR / "Labels" / "labels_consensus.csv"
TRANSCRIPT_DIR = DATA_DIR / "Transcripts"

df = pd.read_csv(LABELS_PATH)
print(f"Total rows: {len(df)}")

df = df[df["EmoClass"] != "X"]
print(f"\nRemaining after removing No agreement: {len(df)}")
print(df["EmoClass"].value_counts())

def load_transcript(filename):
    txt_name = Path(filename).stem + ".txt"
    txt_path = TRANSCRIPT_DIR / txt_name
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    return None

df["transcript"] = df["FileName"].apply(load_transcript)
missing = df["transcript"].isna().sum()
print(f"\nUtterances without a transcript: {missing}")
df = df.dropna(subset=["transcript"])
print(f"Remaining after merging transcripts: {len(df)}")

PERSONAL_DISCLOSURE_PATTERNS = [
    r"\bI feel\b", r"\bI felt\b", r"\bI'm feeling\b",
    r"\bI've been\b", r"\bI have been\b",
    r"\bI'm going through\b", r"\bI went through\b",
    r"\bI want to share\b", r"\bI need to\b", r"\bI need help\b",
    r"\bI don't know what to do\b", r"\bI'm struggling\b",
    r"\bmy life\b", r"\bmy situation\b",
    r"\bI'm scared\b", r"\bI'm worried\b", r"\bI'm happy\b",
    r"\bI'm excited\b", r"\bI'm grateful\b", r"\bI'm proud\b",
]
pattern = re.compile("|".join(PERSONAL_DISCLOSURE_PATTERNS), re.IGNORECASE)
df["is_personal_disclosure"] = df["transcript"].apply(lambda x: bool(pattern.search(x)))

print(f"\n=== Keyword screening results ===")
print(f"Total candidates: {len(df)}")
print(f"Matched personal disclosure keywords: {df['is_personal_disclosure'].sum()}")
print(f"Share: {df['is_personal_disclosure'].mean():.1%}")

print(f"\n=== Matched utterances by emotion category ===")
print(df[df["is_personal_disclosure"]]["EmoClass"].value_counts())

print(f"\n=== Matched utterances by Split_Set ===")
print(df[df["is_personal_disclosure"]]["Split_Set"].value_counts())

output_path = Path(".") / "filtered_candidates_pilot.csv"
df[df["is_personal_disclosure"]].to_csv(output_path, index=False)
print(f"\nResults saved to: {output_path}")