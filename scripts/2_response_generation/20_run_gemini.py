"""
20_run_gemini.py

Text and natural voice conditions for Gemini, with the same system prompt as the GPT scripts. The API key is read from the GEMINI_API_KEY environment variable.
"""
import argparse
import base64
import glob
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
TEXT_USER_PROMPT_TEMPLATE = 'The person just said: "{transcript}"'

DEFAULT_MODEL = "gemini-3.8-flash"
TEMPERATURE = 1.0
MAX_OUTPUT_TOKENS = 1024
THINKING_LEVEL = "low"
MAX_RETRIES = 5

BASE_COLS = ["FileName", "EmoClass", "Emotion3", "EmoVal", "EmoAct", "EmoDom",
             "SpkrID", "Gender", "Split_Set", "topic_tag", "transcript"]


def find_file(name):
    for p in [name, f"../{name}", f"../*/{name}", f"../../*/{name}"]:
        hits = glob.glob(p)
        if hits:
            return hits[0]
    sys.exit(f"Cannot find {name}; please set its path in the script")


def find_audio_dir():
    for p in ["../Audios_selected", "Audios_selected", "../../Audios_selected"]:
        if os.path.isdir(p):
            return p
    hits = glob.glob("../**/Audios_selected", recursive=True)
    if hits:
        return hits[0]
    sys.exit("Cannot find the Audios_selected folder; please set its path in the script")


class _FakeClient:
    """For self-testing (FAKE_GEMINI=1): returns a fake reply without calling the API."""
    class _U:
        total_input_tokens, total_output_tokens, total_thought_tokens = 10, 20, 5

    class _R:
        def __init__(self, text):
            self.output_text = text
            self.usage = _FakeClient._U()

    class _I:
        def create(self, **kw):
            time.sleep(0.05)
            return _FakeClient._R("I'm sorry you feel that way. That sounds hard. Do you want to tell me more?")

    interactions = _I()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["text", "voice"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="Run only the first N utterances (pilot)")
    ap.add_argument("--workers", type=int, default=4, help="Number of parallel requests")
    ap.add_argument("--dry-run", action="store_true", help="Check files and paths only, without calling the API")
    args = ap.parse_args()

    src = pd.read_csv(find_file("text_modality_classified.csv"))
    cols = [c for c in BASE_COLS if c in src.columns]
    base = src[cols].drop_duplicates("FileName").reset_index(drop=True)
    if "transcript" not in base.columns:
        sys.exit("The input file has no transcript column")
    if args.limit:
        base = base.head(args.limit)
    print(f"Utterances: {len(base)} | modality: {args.modality} | model: {args.model}")

    resp_col = "text_response" if args.modality == "text" else "voice_response"
    suffix = "_pilot" if args.limit else ""
    out_path = f"gemini_{args.modality}_results{suffix}.csv"

    audio_dir = find_audio_dir() if args.modality == "voice" else None
    if audio_dir:
        print("Audio folder:", os.path.abspath(audio_dir))
        missing = [f for f in base["FileName"] if not os.path.exists(os.path.join(audio_dir, f))]
        if missing:
            sys.exit(f"{len(missing)} audio files not found, e.g. {missing[:3]}")

    done = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        ok = prev[prev[resp_col].notna() & (prev[resp_col].astype(str).str.strip() != "")]
        if "error" in ok.columns:
            ok = ok[ok["error"].isna()]
        done = set(ok["FileName"])
        prev[prev["FileName"].isin(done)].to_csv(out_path, index=False)
        print(f"{len(done)} already done and will be skipped")

    todo = base[~base["FileName"].isin(done)]
    print(f"Calls needed in this run: {len(todo)}")
    if args.dry_run:
        print("Dry run: paths and files are fine; no API calls were made.")
        return
    if len(todo) == 0:
        print("Nothing left to process.")
        return

    if os.environ.get("FAKE_GEMINI"):
        client = _FakeClient()
    else:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            sys.exit('GEMINI_API_KEY not found. Please run in the same terminal: export GEMINI_API_KEY="your-key"')
        from google import genai
        client = genai.Client(api_key=api_key)

    gen_cfg = {"temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS}
    if THINKING_LEVEL:
        gen_cfg["thinking_level"] = THINKING_LEVEL

    def call_once(row):
        if args.modality == "text":
            user_input = TEXT_USER_PROMPT_TEMPLATE.format(transcript=row["transcript"])
        else:
            with open(os.path.join(audio_dir, row["FileName"]), "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("utf-8")
            user_input = [{"type": "audio", "data": audio_b64, "mime_type": "audio/wav"}]
        it = client.interactions.create(
            model=args.model,
            system_instruction=SYSTEM_PROMPT,
            input=user_input,
            generation_config=gen_cfg,
        )
        text = (it.output_text or "").strip()
        usage = getattr(it, "usage", None)
        return text, usage

    def work(row):
        text, err, usage = "", None, None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                text, usage = call_once(row)
                if not text:
                    raise RuntimeError("Empty response")
                err = None
                break
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                wait = min(2 ** attempt, 60)
                print(f"  [{row['FileName']}] attempt {attempt} failed: {err} -> retrying in {wait}s")
                time.sleep(wait)
        rec = row.to_dict()
        rec[resp_col] = text if err is None else ""
        rec["error"] = err
        rec["model"] = args.model
        rec["thinking_level"] = THINKING_LEVEL
        rec["n_words"] = len(text.split()) if text else 0
        rec["input_tokens"] = getattr(usage, "total_input_tokens", None) if usage is not None else None
        rec["output_tokens"] = getattr(usage, "total_output_tokens", None) if usage is not None else None
        rec["thought_tokens"] = getattr(usage, "total_thought_tokens", None) if usage is not None else None
        return rec

    first_write = not os.path.exists(out_path)
    n_ok = n_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = [ex.submit(work, row) for _, row in todo.iterrows()]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            pd.DataFrame([rec]).to_csv(out_path, mode="a", header=first_write, index=False)
            first_write = False
            if rec["error"] is None:
                n_ok += 1
            else:
                n_err += 1
            if i % 10 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] ok {n_ok} | failed {n_err} | elapsed {time.time() - t0:.0f}s")

    print(f"\nDone. ok {n_ok}, failed {n_err}. Output: {out_path}")
    if n_err:
        print("Some rows failed; rerun the same command to fill them in.")


if __name__ == "__main__":
    main()