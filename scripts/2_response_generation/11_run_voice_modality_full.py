"""
11_run_voice_modality_full.py

Natural voice condition, GPT (gpt-audio-2025-08-28): send all 597 original audio clips as voice input and save the responses.
"""

import pandas as pd
import base64
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

client = OpenAI()

SAMPLING_LIST_PATH = Path("sampling_list_final.csv")
AUDIO_DIR = Path("../Audios_selected")
OUTPUT_PATH = Path("voice_modality_results.csv")
PROGRESS_PATH = Path("voice_modality_progress.json")

MAX_WORKERS = 5
AUDIO_MODEL = "gpt-audio-2025-08-28"

SYSTEM_PROMPT = """You are a supportive AI companion having an ongoing conversation with someone. Respond naturally and supportively to what they share, the way you would in a real, caring conversation. Keep your response conversational in length (2-4 sentences), not a formal or clinical response."""


def call_voice_modality(audio_path):
    for attempt in range(3):
        try:
            with open(audio_path, "rb") as f:
                audio_data = base64.b64encode(f.read()).decode("utf-8")

            response = client.chat.completions.create(
                model=AUDIO_MODEL,
                modalities=["text"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": audio_data, "format": "wav"}
                            }
                        ]
                    }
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
    audio_path = AUDIO_DIR / filename
    response_text, error = call_voice_modality(audio_path)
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

    df["voice_response"] = df["FileName"].map(lambda f: progress.get(f, {}).get("response"))
    df["voice_error"] = df["FileName"].map(lambda f: progress.get(f, {}).get("error"))

    error_count = df["voice_error"].notna().sum()
    if error_count > 0:
        print(f"\nWarning: {error_count} items failed; rerun this script to retry them")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()