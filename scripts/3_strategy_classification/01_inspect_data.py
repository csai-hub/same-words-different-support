"""
01_inspect_data.py

Inspect the structure of ESConv.json and strategy.json before preprocessing.
"""

import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("../data")
ESCONV_PATH = DATA_DIR / "ESConv.json"
STRATEGY_PATH = DATA_DIR / "strategy.json"

print("=" * 60)
print("strategy.json content:")
print("=" * 60)
with open(STRATEGY_PATH, "r") as f:
    strategy_data = json.load(f)
print(json.dumps(strategy_data, indent=2))

print("\n" + "=" * 60)
print("ESConv.json structure:")
print("=" * 60)
with open(ESCONV_PATH, "r") as f:
    esconv_data = json.load(f)

print(f"Top-level type: {type(esconv_data)}")
print(f"Number of dialogues: {len(esconv_data)}")

print("\n" + "=" * 60)
print("Top-level fields of the first dialogue:")
print("=" * 60)
first_conv = esconv_data[0]
print(f"Fields: {list(first_conv.keys())}")

print("\n" + "=" * 60)
print("dialog field of the first dialogue (first 3 turns):")
print("=" * 60)
if "dialog" in first_conv:
    dialog = first_conv["dialog"]
    print(f"Number of turns in dialog: {len(dialog)}")
    for i, turn in enumerate(dialog[:3]):
        print(f"\n--- Turn {i} ---")
        print(json.dumps(turn, indent=2))
else:
    print("No 'dialog' field found; the actual fields are:", list(first_conv.keys()))

print("\n" + "=" * 60)
print("Counts of all strategy labels:")
print("=" * 60)

strategy_counter = Counter()
for conv in esconv_data:
    if "dialog" in conv:
        for turn in conv["dialog"]:
            if "annotation" in turn and turn["annotation"]:
                strategy = turn["annotation"].get("strategy")
                if strategy:
                    strategy_counter[strategy] += 1

print(strategy_counter)
print(f"\nTotal strategy annotations: {sum(strategy_counter.values())}")
print(f"Number of strategy categories: {len(strategy_counter)}")