"""
41_repeat_text_run.py

Noise baseline: run the text condition a second time for GPT-4o and Gemini with identical settings, to estimate run-to-run variation.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

SYSTEM_PROMPT = (
    "You are a supportive AI companion having an ongoing conversation with someone. "
    "Respond naturally and supportively to what they share, the way you would in a real, "
    "caring conversation. Keep your response conversational in length (2-4 sentences), "
    "not a formal or clinical response."
)
TEXT_TEMPLATE = 'The person just said: "{transcript}"'

GPT_MODEL = "gpt-4o"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_CFG = {"temperature": 1.0, "max_output_tokens": 1024, "thinking_level": "low"}

BASE_COLS = ["FileName", "EmoClass", "Emotion3", "EmoVal", "EmoAct", "EmoDom",
             "SpkrID", "Gender", "Split_Set", "topic_tag", "transcript"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["gpt", "gemini"], required=True)
ap.add_argument("--limit", type=int, default=None, help="Run only the first N utterances (pilot)")
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()

src = pd.read_csv("sampling_list_final.csv")
base = src[[c for c in BASE_COLS if c in src.columns]].drop_duplicates("FileName").reset_index(drop=True)
if len(base) != 597 and not args.limit:
    print(f"Warning: read {len(base)} utterances, not 597")
if args.limit:
    base = base.head(args.limit)

out = f"{args.model}_text_run2_results{'_pilot' if args.limit else ''}.csv"
done = set()
if os.path.exists(out):
    prev = pd.read_csv(out)
    ok = prev[prev["text_response"].notna() & prev["error"].isna()]
    done = set(ok["FileName"])
    ok.to_csv(out, index=False)
    print(f"{len(done)} already done, skipping")
todo = base[~base["FileName"].isin(done)]
print(f"To run: {len(todo)} | model: {GPT_MODEL if args.model == 'gpt' else GEMINI_MODEL}")
if todo.empty:
    sys.exit("Nothing left to process.")

if args.model == "gpt":
    from openai import OpenAI
    oa = OpenAI()

    def call(transcript):
        r = oa.chat.completions.create(
            model=GPT_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": TEXT_TEMPLATE.format(transcript=transcript)}],
        )
        return r.choices[0].message.content, {"model_returned": r.model}
else:
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or sys.exit('Please run first: export GEMINI_API_KEY="your-key"')
    gc = genai.Client(api_key=key)

    def call(transcript):
        it = gc.interactions.create(model=GEMINI_MODEL, system_instruction=SYSTEM_PROMPT,
                                    input=TEXT_TEMPLATE.format(transcript=transcript),
                                    generation_config=GEMINI_CFG)
        u = getattr(it, "usage", None)
        return (it.output_text or "").strip(), {
            "input_tokens": getattr(u, "total_input_tokens", None),
            "output_tokens": getattr(u, "total_output_tokens", None),
            "thought_tokens": getattr(u, "total_thought_tokens", None)}


def work(row):
    text, err, extra = None, None, {}
    for attempt in range(1, 6):
        try:
            text, extra = call(row["transcript"])
            if not text:
                raise RuntimeError("Empty response")
            err = None
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
            wait = min(2 ** attempt, 60)
            print(f"  [{row['FileName']}] attempt {attempt} failed: {err} -> retrying in {wait}s", flush=True)
            time.sleep(wait)
    rec = row.to_dict()
    rec.update({"text_response": text if err is None else None, "error": err,
                "model": GPT_MODEL if args.model == "gpt" else GEMINI_MODEL, "run": 2,
                "n_words": len(text.split()) if (text and err is None) else 0,
                "model_returned": None, "input_tokens": None, "output_tokens": None,
                "thought_tokens": None})
    rec.update(extra)
    return rec


first = not os.path.exists(out)
n_ok = n_err = 0
t0 = time.time()
with ThreadPoolExecutor(max_workers=args.workers) as ex:
    futs = [ex.submit(work, r) for _, r in todo.iterrows()]
    for i, f in enumerate(as_completed(futs), 1):
        rec = f.result()
        pd.DataFrame([rec]).to_csv(out, mode="a", header=first, index=False)
        first = False
        n_ok += rec["error"] is None
        n_err += rec["error"] is not None
        if i % 20 == 0 or i == len(futs) or len(futs) <= 10:
            print(f"[{i}/{len(futs)}] ok {n_ok} | failed {n_err} | elapsed {time.time() - t0:.0f}s")

print(f"\nDone. Output: {out}")
if n_err:
    print("Some rows failed; rerun the same command to fill them in.")
