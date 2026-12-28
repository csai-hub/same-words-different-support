"""
44_run_qwen_new.py

Additional Qwen2.5-Omni-7B conditions with settings identical to script 28: text run 2 (--condition text_run2) and neutral TTS voice (--condition tts_voice).
"""
import argparse
import glob
import os
import sys
import time

import pandas as pd

SYSTEM_PROMPT = (
    "You are a supportive AI companion having an ongoing conversation with someone. "
    "Respond naturally and supportively to what they share, the way you would in a real, "
    "caring conversation. Keep your response conversational in length (2-4 sentences), "
    "not a formal or clinical response."
)
TEXT_USER_PROMPT_TEMPLATE = 'The person just said: "{transcript}"'

DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-7B"
TEMPERATURE = 1.0
MAX_NEW_TOKENS = 512
MAX_RETRIES = 2

BASE_COLS = ["FileName", "EmoClass", "Emotion3", "EmoVal", "EmoAct", "EmoDom",
             "SpkrID", "Gender", "Split_Set", "topic_tag", "transcript"]


def find_file(name):
    for p in [f"../data/{name}", name, f"../{name}", f"../*/{name}"]:
        hits = glob.glob(p)
        if hits:
            return hits[0]
    sys.exit(f"Cannot find {name}; please set its path in the script")


def find_audio_dir():
    for p in ["../data/Audios_selected", "../Audios_selected", "Audios_selected"]:
        if os.path.isdir(p):
            return p
    hits = glob.glob("../**/Audios_selected", recursive=True)
    if hits:
        return hits[0]
    sys.exit("Cannot find the Audios_selected folder; please set its path in the script")


def load_model(model_path, max_mem_gib):
    import torch
    if "2.5" in model_path:
        from transformers import Qwen2_5OmniForConditionalGeneration as M, Qwen2_5OmniProcessor as P
        print("Loading Qwen2.5-Omni (about 20 GB is downloaded on first use)...")
    else:
        from transformers import Qwen3OmniMoeForConditionalGeneration as M, Qwen3OmniMoeProcessor as P
        print("Loading Qwen3-Omni (about 70 GB is downloaded on first use)...")
    t0 = time.time()
    n_gpu = torch.cuda.device_count()
    max_memory = {i: f"{max_mem_gib}GiB" for i in range(n_gpu)}
    print(f"Visible GPUs: {n_gpu}, up to {max_mem_gib} GiB each")
    model = M.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
    )
    model.disable_talker()
    model.eval()
    processor = P.from_pretrained(model_path)
    print(f"Model loaded in {time.time() - t0:.0f}s")
    if hasattr(model, "hf_device_map"):
        devs = sorted({str(v) for v in model.hf_device_map.values()})
        print("Model placement:", devs)
    return model, processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["text_run2", "tts_voice"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="Run only N utterances (the first N after shuffling)")
    ap.add_argument("--pilot", action="store_true", help="Write to *_pilot.csv instead of the main output file")
    ap.add_argument("--dry-run", action="store_true", help="Check files and paths only, without loading the model")
    ap.add_argument("--max-mem-gib", type=int, default=38, help="Maximum GPU memory per device (GiB)")
    args = ap.parse_args()
    args.modality = "text" if args.condition == "text_run2" else "voice"

    src = pd.read_csv(find_file("text_modality_classified.csv"))
    cols = [c for c in BASE_COLS if c in src.columns]
    base = src[cols].drop_duplicates("FileName").reset_index(drop=True)
    if "transcript" not in base.columns:
        sys.exit("The input file has no transcript column")
    base = base.sample(frac=1, random_state=42).reset_index(drop=True)
    if args.limit:
        base = base.head(args.limit)
    print(f"Utterances: {len(base)} | condition: {args.condition} | model: {args.model}")
    if "Emotion3" in base.columns:
        print("Emotion distribution:", base["Emotion3"].value_counts().to_dict())

    resp_col = "text_response" if args.modality == "text" else "voice_response"
    suffix = "_pilot" if args.pilot else ""
    out_path = f"../data/qwen_{args.condition}_results{suffix}.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    audio_dir = "../data/Audios_tts" if args.modality == "voice" else None
    if audio_dir and not os.path.isdir(audio_dir):
        sys.exit("Cannot find ../data/Audios_tts; please upload the TTS audio first")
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
    print(f"To generate in this run: {len(todo)} | output: {os.path.abspath(out_path)}")
    if args.dry_run:
        print("Dry run: paths and files are fine; the model was not loaded.")
        return
    if len(todo) == 0:
        print("Nothing left to process.")
        return

    import torch
    from qwen_omni_utils import process_mm_info
    model, processor = load_model(args.model, args.max_mem_gib)

    def call_once(row):
        if args.modality == "text":
            user_content = [{"type": "text",
                             "text": TEXT_USER_PROMPT_TEMPLATE.format(transcript=row["transcript"])}]
        else:
            user_content = [{"type": "audio", "audio": os.path.join(audio_dir, row["FileName"])}]
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = processor(text=prompt, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(model.device).to(model.dtype)
        n_in = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.thinker.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
            )
        seq = getattr(out, "sequences", out)
        gen = seq[:, n_in:]
        text = processor.batch_decode(gen, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0].strip()
        return text, n_in, int(gen.shape[1])

    first_write = not os.path.exists(out_path)
    n_ok = n_err = 0
    t0 = time.time()
    for i, (_, row) in enumerate(todo.iterrows(), 1):
        text, err, n_in, n_out = "", None, None, None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                text, n_in, n_out = call_once(row)
                if not text:
                    raise RuntimeError("Empty response")
                err = None
                break
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"  [{row['FileName']}] attempt {attempt} failed: {err}")
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
        rec = row.to_dict()
        rec[resp_col] = text if err is None else ""
        rec["error"] = err
        rec["model"] = args.model
        rec["thinking_level"] = None
        rec["n_words"] = len(text.split()) if text else 0
        rec["input_tokens"] = n_in
        rec["output_tokens"] = n_out
        rec["thought_tokens"] = None
        rec["condition"] = args.condition
        pd.DataFrame([rec]).to_csv(out_path, mode="a", header=first_write, index=False)
        first_write = False
        if err is None:
            n_ok += 1
        else:
            n_err += 1
        if i <= 3:
            print(f"\n--- {row['FileName']} ({row.get('Emotion3', '')}) ---\n{text}\n")
        if i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"[{i}/{len(todo)}] ok {n_ok} | failed {n_err} | elapsed {el:.0f}s | "
                  f"mean {el / i:.1f}s per item | about {el / i * (len(todo) - i) / 60:.0f} min left")

    print(f"\nDone. ok {n_ok}, failed {n_err}. Output: {out_path}")
    if n_err:
        print("Some rows failed; rerun the same command to fill them in.")


if __name__ == "__main__":
    main()
