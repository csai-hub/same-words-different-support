"""
06_classify_other_model.py

Label the support strategy of the Gemini or Qwen text and natural voice responses with the same classifier. Usage: python 06_classify_other_model.py gemini
"""

import sys
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

if len(sys.argv) != 2:
    sys.exit("Usage: python 06_classify_other_model.py <prefix, e.g. gemini>")
PREFIX = sys.argv[1]

DATA_DIR = Path("../data")
MODEL_DIR = Path("../outputs/final_model")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | model prefix: {PREFIX}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()
id2label = model.config.id2label
print(f"Label set: {id2label}")


def classify_text(text, max_length=128):
    if pd.isna(text) or not str(text).strip():
        return None, None
    encoding = tokenizer(
        str(text),
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**encoding).logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()
    return id2label[pred_id], confidence


def run(modality, col):
    in_path = DATA_DIR / f"{PREFIX}_{modality}_results.csv"
    out_path = DATA_DIR / f"{PREFIX}_{modality}_classified.csv"
    print(f"\n=== {modality} responses: {in_path} ===")
    df = pd.read_csv(in_path)
    print(f"Total: {len(df)}")
    labels, confs = [], []
    for i, row in df.iterrows():
        s, c = classify_text(row[col])
        labels.append(s)
        confs.append(c)
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(df)}")
    df["strategy_label"] = labels
    df["strategy_confidence"] = confs
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(df["strategy_label"].value_counts(dropna=False))


run("text", "text_response")
run("voice", "voice_response")
print("\n=== All done ===")