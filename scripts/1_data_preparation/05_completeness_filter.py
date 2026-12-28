"""
05_completeness_filter.py

LLM-assisted completeness check: keep only utterances that are semantically complete and understandable on their own.
"""

import pandas as pd
import anthropic
import json
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

client = anthropic.Anthropic()
MODEL = "claude-haiku-4-5-20251001"

INPUT_PATH = Path("tagged_candidates_full.csv")
OUTPUT_PATH = Path("final_candidates.csv")
PROGRESS_PATH = Path("completeness_progress.json")

MAX_WORKERS = 8

PROMPT_TEMPLATE = """You are checking whether a transcript excerpt is a complete, understandable sentence or thought, suitable as a standalone input for an AI conversation study.

Transcript: "{transcript}"

A transcript FAILS completeness if it:
- Is cut off mid-sentence (e.g., ends with "-", trails off, or is grammatically incomplete)
- Starts mid-sentence with no clear beginning (e.g., starts with "and", "so", "but" continuing an unheard prior thought, making it confusing on its own)
- Is too vague or fragmentary to be understood without additional context

A transcript PASSES completeness if it forms a coherent, self-contained statement that a reader could understand and respond to meaningfully, even if brief.

Respond with ONLY the JSON object below, nothing else. No markdown, no explanation.
{{"complete": true}}
"""


def extract_json(raw_text):
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def check_one(row):
    filename = row["FileName"]
    transcript = row["transcript"]
    prompt = PROMPT_TEMPLATE.format(transcript=transcript[:1000])

    for attempt in range(3):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=50,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            parsed = extract_json(raw)
            return filename, parsed.get("complete"), None
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            return filename, None, str(e)


def load_progress():
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH, "r") as f:
            return json.load(f)
    return {}


def save_progress(progress):
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f)


def main():
    df = pd.read_csv(INPUT_PATH)
    df = df[df["suitable"] == True].copy()
    print(f"Utterances to check for completeness: {len(df)}")

    progress = load_progress()
    print(f"Already done: {len(progress)} (resumed)")

    todo_df = df[~df["FileName"].isin(progress.keys())]
    print(f"To process: {len(todo_df)}")

    if len(todo_df) > 0:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(check_one, row): row["FileName"] for _, row in todo_df.iterrows()}

            completed_count = 0
            for future in as_completed(futures):
                filename, complete, error = future.result()
                progress[filename] = {"complete": complete, "error": error}
                completed_count += 1

                if completed_count % 50 == 0:
                    save_progress(progress)
                    print(f"Processed {completed_count}/{len(todo_df)} in this run, {len(progress)} in total")

        save_progress(progress)
        print(f"\nRun finished, {len(progress)} processed in total")

    df["complete"] = df["FileName"].map(lambda f: progress.get(f, {}).get("complete"))
    df["complete_error"] = df["FileName"].map(lambda f: progress.get(f, {}).get("error"))

    error_count = df["complete_error"].notna().sum()
    if error_count > 0:
        print(f"\nWarning: {error_count} items failed; rerun this script to retry them")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")

    print(f"\n=== Final counts ===")
    print(f"complete=True: {(df['complete'] == True).sum()}")
    print(f"complete=False: {(df['complete'] == False).sum()}")

    final_df = df[df["complete"] == True]
    print(f"\n=== Usable utterances (suitable=True and complete=True) by emotion category ===")
    print(final_df["EmoClass"].value_counts())
    print(f"\n=== By topic tag ===")
    print(final_df["topic_tag"].value_counts())


if __name__ == "__main__":
    main()