"""
04_classify_msp_responses.py

Label the support strategy of the GPT text and natural voice responses with the trained classifier.
"""

import json
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATA_DIR = Path("../data")
MODEL_DIR = Path("../outputs/final_model")

TEXT_INPUT = DATA_DIR / "text_modality_results.csv"
VOICE_INPUT = DATA_DIR / "voice_modality_results.csv"

TEXT_OUTPUT = DATA_DIR / "text_modality_classified.csv"
VOICE_OUTPUT = DATA_DIR / "voice_modality_classified.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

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
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    return id2label[pred_id], confidence

print("\n=== Text responses ===")
df_text = pd.read_csv(TEXT_INPUT)
print(f"Total: {len(df_text)}")

strategies = []
confidences = []
for i, row in df_text.iterrows():
    strategy, conf = classify_text(row["text_response"])
    strategies.append(strategy)
    confidences.append(conf)
    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(df_text)}")

df_text["strategy_label"] = strategies
df_text["strategy_confidence"] = confidences
df_text.to_csv(TEXT_OUTPUT, index=False)
print(f"Text labels saved to: {TEXT_OUTPUT}")
print(df_text["strategy_label"].value_counts())

print("\n=== Voice responses ===")
df_voice = pd.read_csv(VOICE_INPUT)
print(f"Total: {len(df_voice)}")

strategies = []
confidences = []
for i, row in df_voice.iterrows():
    strategy, conf = classify_text(row["voice_response"])
    strategies.append(strategy)
    confidences.append(conf)
    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(df_voice)}")

df_voice["strategy_label"] = strategies
df_voice["strategy_confidence"] = confidences
df_voice.to_csv(VOICE_OUTPUT, index=False)
print(f"Voice labels saved to: {VOICE_OUTPUT}")
print(df_voice["strategy_label"].value_counts())

print("\n=== All done ===")