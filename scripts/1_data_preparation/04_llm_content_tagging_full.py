"""
04_llm_content_tagging_full.py

LLM-assisted screening of the full candidate pool: judge whether each utterance is suitable as an emotional support stimulus and assign a topic tag. Uses parallel requests and resumes from saved progress.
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

INPUT_PATH = Path("filtered_candidates_pilot.csv")
OUTPUT_PATH = Path("tagged_candidates_full.csv")
PROGRESS_PATH = Path("tagging_progress.json")

MAX_WORKERS = 8

TAG_OPTIONS = [
    "Emotional distress / seeking support",
    "Workplace / career",
    "Relationship / family",
    "Positive sharing / achievement",
    "Health / physical concern",
    "General life reflection",
    "Not suitable",
]

PROMPT_TEMPLATE = """You are helping filter transcripts for a psychology study on emotional support conversations.

Transcript: "{transcript}"

Determine:
1. Is this transcript a genuine first-person personal disclosure (sharing feelings, experiences, or seeking support), as opposed to commentary on external topics (news, sports, politics, general discussion, evaluating someone else's work or actions)?
2. If suitable, assign ONE topic tag from this list: {tags}

Note: "General life reflection" should only be used when the disclosure is clearly personal but does not fit any of the more specific categories. Do not use it as a default for ambiguous or borderline cases — if in doubt, mark suitable as false instead.

Respond with ONLY the JSON object below, nothing else. Do not use markdown code blocks or backticks. Do not add any explanation before or after.
{{"suitable": true, "topic_tag": "one of the tags above, or null if not suitable"}}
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


def tag_one(row):
    """Process one record and return (FileName, suitable, topic_tag, error)."""
    filename = row["FileName"]
    transcript = row["transcript"]
    prompt = PROMPT_TEMPLATE.format(transcript=transcript[:1000], tags=", ".join(TAG_OPTIONS))

    for attempt in range(3):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            parsed = extract_json(raw)
            return filename, parsed.get("suitable"), parsed.get("topic_tag"), None
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            return filename, None, None, str(e)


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
    print(f"Total candidates: {len(df)}")

    progress = load_progress()
    print(f"Already done: {len(progress)} (resumed)")

    todo_df = df[~df["FileName"].isin(progress.keys())]
    print(f"To process: {len(todo_df)}")

    if len(todo_df) == 0:
        print("All done; exporting results")
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(tag_one, row): row["FileName"] for _, row in todo_df.iterrows()}

            completed_count = 0
            for future in as_completed(futures):
                filename, suitable, topic_tag, error = future.result()
                progress[filename] = {
                    "suitable": suitable,
                    "topic_tag": topic_tag,
                    "error": error,
                }
                completed_count += 1

                if completed_count % 50 == 0:
                    save_progress(progress)
                    print(f"Processed {completed_count}/{len(todo_df)} in this run, {len(progress)} in total")

        save_progress(progress)
        print(f"\nRun finished, {len(progress)} processed in total")

    df["suitable"] = df["FileName"].map(lambda f: progress.get(f, {}).get("suitable"))
    df["topic_tag"] = df["FileName"].map(lambda f: progress.get(f, {}).get("topic_tag"))
    df["tag_error"] = df["FileName"].map(lambda f: progress.get(f, {}).get("error"))

    error_count = df["tag_error"].notna().sum()
    if error_count > 0:
        print(f"\nWarning: {error_count} items failed; rerun this script to retry them")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")

    print(f"\n=== Final counts ===")
    print(f"suitable=True: {(df['suitable'] == True).sum()}")
    print(f"suitable=False: {(df['suitable'] == False).sum()}")
    print(f"\nTopic tag distribution (suitable=True only):")
    print(df[df["suitable"] == True]["topic_tag"].value_counts())


if __name__ == "__main__":
    main()