"""
07_prepare_sampling_list.py

Build the final sampling list: map emotion labels to negative/neutral/positive (excluding Other and Surprise) and cap the number of utterances per speaker.
"""

import pandas as pd
from pathlib import Path

INPUT_PATH = Path("final_candidates_v2.csv")
OUTPUT_PATH = Path("sampling_list_final.csv")

MAX_PER_SPEAKER = 5
RANDOM_SEED = 42

df = pd.read_csv(INPUT_PATH)
print(f"Starting total: {len(df)}")

def map_emotion3(emo_class):
    if emo_class == "H":
        return "positive"
    elif emo_class == "N":
        return "neutral"
    elif emo_class in ["A", "S", "F", "D", "C"]:
        return "negative"
    else:
        return None

df["Emotion3"] = df["EmoClass"].apply(map_emotion3)
excluded = df[df["Emotion3"].isna()]
df = df.dropna(subset=["Emotion3"]).copy()
print(f"\nEmotion3 mapping done, excluded Other/Surprise: {len(excluded)}")
print(f"Remaining after mapping: {len(df)}")
print(df["Emotion3"].value_counts())

def limit_speaker(group):
    if group.name == "Unknown":
        return group
    if len(group) > MAX_PER_SPEAKER:
        return group.sample(MAX_PER_SPEAKER, random_state=RANDOM_SEED)
    return group

before_count = len(df)
df = df.groupby("SpkrID", group_keys=False).apply(limit_speaker)
after_count = len(df)
print(f"\nSpeaker capping: {before_count} -> {after_count} (removed {before_count - after_count})")

print(f"\n=== Final sampling list ===")
print(f"Total: {len(df)}")
print(df["Emotion3"].value_counts())

print(f"\n=== Speaker distribution after capping ===")
print(df["SpkrID"].value_counts().head(10))

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")