"""
10_run_text_modality_full.py

Text condition, GPT-4o: send all 597 transcripts as text input and save the responses.
"""

import pandas as pd
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

client = OpenAI()

SAMPLING_LIST_PATH = Path("sampling_list_final.csv")
OUTPUT_PATH = Path("text_modality_results.csv")
PROGRESS_PATH = Path("text_modality_progress.json")

MAX_WORKERS = 8
TEXT_MODEL = "gpt-4o"

SYSTEM_PROMPT = """You are a supportive AI companion having an ongoing conversation with someone. Respond naturally and supportively to what they share, the way you would in a real, caring conversation. Keep your response conversational in length (2-4 sentences), not a formal or clinical response."""


def call_text_modality(transcript):
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f'The person just said: "{transcript}"'}
                ]
            )
            return response.choices[0].message.content, None
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            return None, str(e)


def process_one(row):
    filename = row["FileName"]
    transcript = row["transcript"]
    response_text, error = call_text_modality(transcript)
    return filename, response_text, error


def load_progress():
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH, "r") as f:
            return json.load(f)
    return {}


def save_progress(progress):
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f)


def main():
    df = pd.read_csv(SAMPLING_LIST_PATH)
    print(f"Total: {len(df)}")

    progress = load_progress()
    print(f"Already done: {len(progress)} (resumed)")

    todo_df = df[~df["FileName"].isin(progress.keys())]
    print(f"To process: {len(todo_df)}")

    if len(todo_df) > 0:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_one, row): row["FileName"] for _, row in todo_df.iterrows()}

            completed_count = 0
            for future in as_completed(futures):
                filename, response_text, error = future.result()
                progress[filename] = {"response": response_text, "error": error}
                completed_count += 1

                if completed_count % 20 == 0:
                    save_progress(progress)
                    print(f"Processed {completed_count}/{len(todo_df)}")

        save_progress(progress)
        print(f"\nRun finished, {len(progress)} processed in total")

    df["text_response"] = df["FileName"].map(lambda f: progress.get(f, {}).get("response"))
    df["text_error"] = df["FileName"].map(lambda f: progress.get(f, {}).get("error"))

    error_count = df["text_error"].notna().sum()
    if error_count > 0:
        print(f"\nWarning: {error_count} items failed; rerun this script to retry them")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()