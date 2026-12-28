"""
06_finalize_candidate_pool.py

Finalise the candidate pool: exclude the overly generic "General life reflection" topic, then recheck excluded Neutral utterances and recover those with specific content.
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

INPUT_PATH = Path("final_candidates.csv")
OUTPUT_PATH = Path("final_candidates_v2.csv")
PROGRESS_PATH = Path("neutral_recheck_progress.json")

MAX_WORKERS = 8

PROMPT_TEMPLATE = """You are reviewing a short transcript excerpt for a study on emotional support conversations.

Transcript: "{transcript}"

This excerpt was previously tagged as vague or too generic to elicit a meaningful, differentiated support response. Re-examine it carefully.

Determine: Does this transcript contain SPECIFIC, concrete content (a particular situation, event, person, or circumstance) that a listener could respond to meaningfully with a specific support strategy (e.g. asking a follow-up question, giving specific advice, validating a specific feeling)?

It FAILS if it is purely abstract, generic, or philosophical with no concrete situational anchor (e.g. "that's how i like to be remembered").
It PASSES if it references a specific, identifiable situation, even briefly (e.g. "i've been feeding him small amounts of the canned food the vet gave me" — specific: a sick pet, a vet visit).

Respond with ONLY the JSON object below, nothing else. No markdown, no explanation.
{{"specific": true}}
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
            return filename, parsed.get("specific"), None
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
    complete_df = df[df["complete"] == True].copy()
    print(f"Total after completeness filter (starting point): {len(complete_df)}")

    main_pool = complete_df[complete_df["topic_tag"] != "General life reflection"].copy()
    excluded_pool = complete_df[complete_df["topic_tag"] == "General life reflection"].copy()
    print(f"\nStep 1 - exclude General life reflection:")
    print(f"  Kept (main pool): {len(main_pool)}")
    print(f"  Excluded: {len(excluded_pool)}")

    recheck_pool = excluded_pool[excluded_pool["EmoClass"] == "N"].copy()
    print(f"\nStep 2 - recheck Neutral utterances among the excluded ones:")
    print(f"  To recheck: {len(recheck_pool)}")

    progress = load_progress()
    print(f"  Already done (resumed): {len(progress)}")

    todo_df = recheck_pool[~recheck_pool["FileName"].isin(progress.keys())]
    print(f"  To process: {len(todo_df)}")

    if len(todo_df) > 0:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(check_one, row): row["FileName"] for _, row in todo_df.iterrows()}

            completed_count = 0
            for future in as_completed(futures):
                filename, specific, error = future.result()
                progress[filename] = {"specific": specific, "error": error}
                completed_count += 1

                if completed_count % 20 == 0:
                    save_progress(progress)
                    print(f"  Processed {completed_count}/{len(todo_df)}")

        save_progress(progress)
        print(f"  Recheck finished, {len(progress)} processed in total")

    recheck_pool["specific"] = recheck_pool["FileName"].map(lambda f: progress.get(f, {}).get("specific"))
    recovered = recheck_pool[recheck_pool["specific"] == True].copy()
    print(f"  Passed recheck and added to main pool: {len(recovered)}")

    final_pool = pd.concat([main_pool, recovered], ignore_index=True)
    final_pool.to_csv(OUTPUT_PATH, index=False)

    print(f"\n=== Final candidate pool ===")
    print(f"Total: {len(final_pool)}")
    print(f"Saved to: {OUTPUT_PATH}")

    print(f"\n=== Final three-category distribution ===")
    neg = final_pool[final_pool["EmoClass"].isin(["A", "S", "F", "D", "C"])]
    pos = final_pool[final_pool["EmoClass"] == "H"]
    neu = final_pool[final_pool["EmoClass"] == "N"]
    other = final_pool[final_pool["EmoClass"].isin(["U", "O"])]
    print(f"Negative: {len(neg)}")
    print(f"Positive: {len(pos)}")
    print(f"Neutral: {len(neu)}")
    print(f"Other (U+O, to be excluded): {len(other)}")


if __name__ == "__main__":
    main()