"""
08_extract_audio.py

Copy the 597 selected audio files from the corpus into a separate folder.
"""

import pandas as pd
import shutil
from pathlib import Path

SAMPLING_LIST_PATH = Path("sampling_list_final.csv")
AUDIOS_DIR = Path("../Audios")
OUTPUT_DIR = Path("../Audios_selected")

df = pd.read_csv(SAMPLING_LIST_PATH)
print(f"Sampling list size: {len(df)}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

found = 0
missing = []

for filename in df["FileName"]:
    src_path = AUDIOS_DIR / filename
    dst_path = OUTPUT_DIR / filename

    if src_path.exists():
        shutil.copy2(src_path, dst_path)
        found += 1
    else:
        missing.append(filename)

print(f"\nCopied: {found}")
print(f"Not found: {len(missing)}")

if missing:
    print("\nFiles not found (first 10):")
    for m in missing[:10]:
        print(f"  {m}")
    with open("missing_audio_files.txt", "w") as f:
        f.write("\n".join(missing))
    print(f"\nFull list of missing files saved to: missing_audio_files.txt")

print(f"\nDone; audio files saved in: {OUTPUT_DIR}")