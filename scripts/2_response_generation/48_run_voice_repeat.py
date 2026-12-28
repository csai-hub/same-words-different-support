"""
48_run_voice_repeat.py

Noise baseline for the voice conditions (GPT and Gemini): a second run of the natural voice (--condition voice_run2) or TTS voice (--condition tts_voice_run2) condition with identical settings.
"""
import argparse
import base64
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
GPT_AUDIO_MODEL = "gpt-audio-2025-08-28"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_CFG = {"temperature": 1.0, "max_output_tokens": 1024, "thinking_level": "low"}
BASE_COLS = ["FileName", "EmoClass", "Emotion3", "EmoVal", "EmoAct", "EmoDom",
             "SpkrID", "Gender", "Split_Set", "topic_tag", "transcript"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["gpt", "gemini"], required=True)
ap.add_argument("--condition", choices=["voice_run2", "tts_voice_run2"], required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
AUDIO_DIR = "../Audios_selected" if args.condition == "voice_run2" else "../Audios_tts"
print("Audio folder:", os.path.abspath(AUDIO_DIR))

src = pd.read_csv("sampling_list_final.csv")
base = src[[c for c in BASE_COLS if c in src.columns]].drop_duplicates("FileName").reset_index(drop=True)
if args.limit:
    base = base.head(args.limit)
missing = [f for f in base.FileName if not os.path.exists(os.path.join(AUDIO_DIR, f))]
if missing:
    sys.exit(f"{len(missing)} audio files not found (e.g. {missing[:3]}); please check {AUDIO_DIR}")

out = f"{args.model}_{args.condition}_results{'_pilot' if args.limit else ''}.csv"
done = set()
if os.path.exists(out):
    prev = pd.read_csv(out)
    ok = prev[prev["voice_response"].notna() & prev["error"].isna()]
    done = set(ok["FileName"])
    ok.to_csv(out, index=False)
    print(f"{len(done)} already done, skipping")
todo = base[~base["FileName"].isin(done)]
print(f"To run: {len(todo)} | model: {GPT_AUDIO_MODEL if args.model == 'gpt' else GEMINI_MODEL}")
if todo.empty:
    sys.exit("Nothing left to process.")


def b64(fn):
    with open(os.path.join(AUDIO_DIR, fn), "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


if args.model == "gpt":
    from openai import OpenAI
    oa = OpenAI()

    def call(fn):
        r = oa.chat.completions.create(
            model=GPT_AUDIO_MODEL, modalities=["text"],
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": [
                          {"type": "input_audio", "input_audio": {"data": b64(fn), "format": "wav"}}]}],
        )
        return r.choices[0].message.content, {"model_returned": r.model}
else:
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or sys.exit('Please run first: export GEMINI_API_KEY="your-key"')
    gc = genai.Client(api_key=key)

    def call(fn):
        it = gc.interactions.create(
            model=GEMINI_MODEL, system_instruction=SYSTEM_PROMPT,
            input=[{"type": "audio", "data": b64(fn), "mime_type": "audio/wav"}],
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
            text, extra = call(row["FileName"])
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
    rec.update({"voice_response": text if err is None else None, "error": err,
                "model": GPT_AUDIO_MODEL if args.model == "gpt" else GEMINI_MODEL,
                "condition": args.condition,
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
            print(f"[{i}/{len(futs)}] ok {n_ok} | failed {n_err} | elapsed {time.time() - t0:.0f}s", flush=True)

print(f"\nDone. Output: {out}")
if n_err:
    print("Some rows failed; rerun the same command to fill them in.")
