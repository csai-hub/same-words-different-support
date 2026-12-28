"""
01_load_labels.py

Load the MSP-Podcast consensus labels and partition file and check their structure against the counts reported for the corpus.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path("..")
LABELS_PATH = DATA_DIR / "Labels" / "labels_consensus.csv"
PARTITION_PATH = DATA_DIR / "Partitions.txt"

df_labels = pd.read_csv(LABELS_PATH)

print("=== labels_consensus.csv ===")
print(f"Total rows: {len(df_labels)}")
print(f"Columns: {list(df_labels.columns)}")
print(df_labels.head())
print()

df_partition = pd.read_csv(
    PARTITION_PATH,
    sep=";",
    header=None,
    names=["Partition", "FileName"],
)
df_partition["Partition"] = df_partition["Partition"].str.strip()
df_partition["FileName"] = df_partition["FileName"].str.strip()

print("=== Partitions.txt ===")
print(f"Total rows: {len(df_partition)}")
print(df_partition["Partition"].value_counts())
print()

# ------------------------------------------------------------
#    (Train: 169,190 / Dev: 34,399 / Test1: 46,294 / Test2: 14,822 / Test3: 3,200)
# ------------------------------------------------------------
expected = {
    "Train": 169190,
    "Development": 34399,
    "Test1": 46294,
    "Test2": 14822,
    "Test3": 3200,
}
actual = df_partition["Partition"].value_counts().to_dict()

print("=== Partition counts (actual vs. expected from the corpus paper) ===")
for k, v in expected.items():
    print(f"{k}: actual={actual.get(k, 'missing')}  expected={v}")