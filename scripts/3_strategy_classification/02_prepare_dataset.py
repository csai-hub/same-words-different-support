"""
02_prepare_dataset.py

Extract all supporter utterances and strategy labels from ESConv and split them into train/valid/test sets at the dialogue level (70/15/15).
"""

import json
import random
from pathlib import Path
from collections import Counter

random.seed(13)

DATA_DIR = Path("../data")
ESCONV_PATH = DATA_DIR / "ESConv.json"

with open(ESCONV_PATH, "r") as f:
    data = json.load(f)

print(f"Number of dialogues: {len(data)}")

random.shuffle(data)
dev_size = int(0.15 * len(data))
test_size = int(0.15 * len(data))

valid_convs = data[:dev_size]
test_convs = data[dev_size:dev_size + test_size]
train_convs = data[dev_size + test_size:]

print(f"train dialogues: {len(train_convs)}")
print(f"valid dialogues: {len(valid_convs)}")
print(f"test dialogues: {len(test_convs)}")


def extract_utterances(conversations):
    """Extract all supporter utterances and their strategy labels from a list of dialogues."""
    utterances = []
    for conv in conversations:
        for turn in conv["dialog"]:
            if turn["speaker"] == "supporter" and turn.get("annotation", {}).get("strategy"):
                utterances.append({
                    "text": turn["content"].strip(),
                    "strategy": turn["annotation"]["strategy"],
                })
    return utterances


train_data = extract_utterances(train_convs)
valid_data = extract_utterances(valid_convs)
test_data = extract_utterances(test_convs)

print(f"\ntrain utterances: {len(train_data)}")
print(f"valid utterances: {len(valid_data)}")
print(f"test utterances: {len(test_data)}")

print(f"\ntrain strategy distribution: {Counter(d['strategy'] for d in train_data)}")
print(f"valid strategy distribution: {Counter(d['strategy'] for d in valid_data)}")
print(f"test strategy distribution: {Counter(d['strategy'] for d in test_data)}")

OUTPUT_DIR = Path("../data")
for name, dataset in [("train", train_data), ("valid", valid_data), ("test", test_data)]:
    output_path = OUTPUT_DIR / f"{name}.json"
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved: {output_path}")