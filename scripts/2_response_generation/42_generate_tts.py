"""
42_generate_tts.py

Neutral TTS condition: synthesise all 597 transcripts with ElevenLabs (eleven_multilingual_v2, stability 1.0, style 0). File names match the original audio. The API key is read from ELEVENLABS_API_KEY.
"""
import argparse
import os
import re
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"
TTS_MODEL = "eleven_multilingual_v2"
VOICE_SETTINGS = {"stability": 1.0, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": False}
SAMPLE_RATE = 16000
OUT_DIR = "../Audios_tts"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=2, help="ElevenLabs has a strict concurrency limit; default 2")
ap.add_argument("--voice-id", default=DEFAULT_VOICE_ID)
args = ap.parse_args()

KEY = os.environ.get("ELEVENLABS_API_KEY") or sys.exit('Please run first: export ELEVENLABS_API_KEY="your-key"')
URL = f"https://api.elevenlabs.io/v1/text-to-speech/{args.voice_id}?output_format=pcm_{SAMPLE_RATE}"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("sampling_list_final.csv").drop_duplicates("FileName").reset_index(drop=True)
if args.limit:
    df = df.head(args.limit)
print(f"To process: {len(df)} | voice {args.voice_id} | model {TTS_MODEL}")


def clean(text):
    t = re.sub(r"\[[^\]]*\]", " ", str(text))
    t = re.sub(r"^\s*[\d:]+\]\s*", " ", t)
    t = re.sub(r"\[\s*$", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def save_wav(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def work(row):
    fn = row["FileName"]
    path = os.path.join(OUT_DIR, fn)
    text = clean(row["transcript"])
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return fn, text, "skipped", None
    err = None
    for attempt in range(1, 6):
        try:
            r = requests.post(URL, timeout=120,
                              headers={"xi-api-key": KEY, "Content-Type": "application/json"},
                              json={"text": text, "model_id": TTS_MODEL, "voice_settings": VOICE_SETTINGS})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            if len(r.content) < 1000:
                raise RuntimeError("Returned audio is too short")
            save_wav(path, r.content)
            return fn, text, "ok", None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
            wait = min(2 ** attempt, 60)
            print(f"  [{fn}] attempt {attempt} failed: {err} -> retrying in {wait}s", flush=True)
            time.sleep(wait)
    return fn, text, "failed", err


rows = []
with ThreadPoolExecutor(max_workers=args.workers) as ex:
    futs = [ex.submit(work, r) for _, r in df.iterrows()]
    for i, f in enumerate(as_completed(futs), 1):
        fn, text, status, err = f.result()
        rows.append({"FileName": fn, "tts_text": text, "status": status, "error": err,
                     "voice_id": args.voice_id, "tts_model": TTS_MODEL})
        if i % 20 == 0 or i == len(futs) or len(futs) <= 10:
            print(f"[{i}/{len(futs)}] {fn}: {status}", flush=True)

man = pd.DataFrame(rows)
mpath = "tts_manifest_pilot.csv" if args.limit else "tts_manifest.csv"
man.to_csv(mpath, index=False)
print(f"\nDone. ok/skipped {int((man.status != 'failed').sum())}, failed {int((man.status == 'failed').sum())}")
print(f"Audio in {os.path.abspath(OUT_DIR)}, manifest in {mpath}")
