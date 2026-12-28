"""
51_sentence_compliance.py

Check compliance with the two-to-four-sentence limit in the system prompt for every condition and run.
"""
import re
from pathlib import Path
import pandas as pd

OUT = Path("final_results_v4/data"); OUT.mkdir(parents=True, exist_ok=True)
FILES = {
    "GPT-4o": {"Text 1": "text_modality_classified.csv", "Natural 1": "voice_modality_classified.csv",
               "Text 2": "gpt_text_run2_classified.csv", "Natural 2": "gpt_voice_run2_classified.csv",
               "TTS 1": "gpt_tts_voice_classified.csv", "TTS 2": "gpt_tts_voice_run2_classified.csv"},
    "Gemini": {"Text 1": "gemini_text_classified.csv", "Natural 1": "gemini_voice_classified.csv",
               "Text 2": "gemini_text_run2_classified.csv", "Natural 2": "gemini_voice_run2_classified.csv",
               "TTS 1": "gemini_tts_voice_classified.csv", "TTS 2": "gemini_tts_voice_run2_classified.csv"},
    "Qwen2.5-Omni": {"Text 1": "qwen_text_classified.csv", "Natural 1": "qwen_voice_classified.csv",
                     "Text 2": "qwen_text_run2_classified.csv", "Natural 2": "qwen_voice_run2_classified.csv",
                     "TTS 1": "qwen_tts_voice_classified.csv", "TTS 2": "qwen_tts_voice_run2_classified.csv"},
}


def n_sentences(t):
    parts = [p for p in re.split(r"(?<=[.!?])\s+", str(t).strip()) if re.search(r"[A-Za-z]", p)]
    return len(parts)


rows = []
for m, fs in FILES.items():
    for cond, f in fs.items():
        d = pd.read_csv(f)
        col = "text_response" if "text_response" in d else "voice_response"
        n = d[col].dropna().map(n_sentences)
        rows.append({"model": m, "condition": cond, "N": len(n),
                     "pct_2_to_4": round(100 * n.between(2, 4).mean(), 1),
                     "pct_under_2": round(100 * (n < 2).mean(), 1),
                     "pct_over_4": round(100 * (n > 4).mean(), 1),
                     "median_sentences": n.median()})
R = pd.DataFrame(rows)
R.to_csv(OUT / "TS18_sentence_compliance.csv", index=False)
print(R.to_string(index=False))
