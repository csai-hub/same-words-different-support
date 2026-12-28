# Data

The files in this folder are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). Please cite the manuscript (see the main README) if you use them.

## utterance_ids.csv

The 597 MSP-Podcast utterances used in the study (one row per utterance).

| Column | Description |
|---|---|
| FileName | MSP-Podcast file name |
| topic_tag | Topic assigned during LLM-assisted screening (Section 3.2) |

## strategy_labels.csv

One row per model response: 597 utterances x 3 models x 3 input conditions x 2 runs = 10,746 rows.

| Column | Description |
|---|---|
| FileName | MSP-Podcast file name |
| model | GPT-4o, Gemini, or Qwen2.5-Omni |
| condition | text, tts_voice (neutral synthesised speech), or natural_voice (original audio) |
| run | 1 or 2 (run 2 is the repeat run used for the noise baseline) |
| strategy_label | Support strategy predicted by the retrained SSP-BERT classifier |
| strategy_confidence | Classifier probability of the predicted label |
| n_words | Number of words in the response |
| gemini_thought_tokens | Gemini reasoning tokens (Gemini only) |

## What is not included

- MSP-Podcast audio, transcripts, emotion labels and VAD ratings. These are available to researchers under a licence agreement with the MSP Lab and cannot be redistributed. With access to the corpus, the FileName column can be used to join these files with the corpus labels.
- The text of the model responses, because responses often repeat or paraphrase the speaker's words.
