"""
45_classify_new_runs.py

Label the support strategy of the text run 2 and TTS voice responses for all three models with the same classifier (max_length 128, highest-probability label, confidence recorded).
"""
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATA_DIR = Path("../data")
MODEL_DIR = Path("../outputs/final_model")
JOBS = [(f"{m}_text_run2", "text_response") for m in ("gpt", "gemini", "qwen")] + \
       [(f"{m}_tts_voice", "voice_response") for m in ("gpt", "gemini", "qwen")]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()
id2label = model.config.id2label


def classify_text(text, max_length=128):
    if pd.isna(text) or not str(text).strip():
        return None, None
    enc = tokenizer(str(text), truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)
        pid = torch.argmax(probs, dim=-1).item()
    return id2label[pid], probs[0][pid].item()


for name, col in JOBS:
    inp = DATA_DIR / f"{name}_results.csv"
    if not inp.exists():
        print(f"\nSkipped (file not found): {inp}")
        continue
    df = pd.read_csv(inp)
    print(f"\n=== {name}: {len(df)} rows ===")
    out = [classify_text(t) for t in df[col]]
    df["strategy_label"] = [o[0] for o in out]
    df["strategy_confidence"] = [o[1] for o in out]
    dst = DATA_DIR / f"{name}_classified.csv"
    df.to_csv(dst, index=False)
    print(f"Saved: {dst}")
    print(df["strategy_label"].value_counts(dropna=False).to_string())

print("\n=== All done ===")
