# Same Words, Different Support

Code and data for the following manuscript:

> "Same Words, Different Support: How Voice Input and Emotional Valence Shape Support Strategies in Multimodal Large Language Models," manuscript, 2026. Author details are withheld during review.

The study presents 597 naturalistic emotional utterances from the MSP-Podcast corpus to three multimodal large language models (GPT-4o, Gemini, and Qwen2.5-Omni) as text, as neutral synthesised speech (TTS voice), and as the original audio (natural voice). Each condition was run twice. A retrained SSP-BERT classifier labels the support strategy of every response.

## Repository structure

```
data/                      strategy labels for all 10,746 responses and the 597 utterance IDs
scripts/
  1_data_preparation/      screening and sampling of MSP-Podcast utterances
  2_response_generation/   model calls for every condition and run, and TTS generation
  3_strategy_classification/
  4_analysis/              statistical tests, tables and figures in the manuscript
system_prompt.txt          the exact prompt sent to every model
requirements.txt
```

Scripts keep their original numbers, so the order of the numbers is the order in which they were run.

## Models and settings

| Model | Text input | Voice input | Settings |
|---|---|---|---|
| GPT-4o | `gpt-4o` | `gpt-audio-2025-08-28` | API defaults |
| Gemini | `gemini-3.8-flash` | `gemini-3.8-flash` | temperature 1.0, max_output_tokens 1024, thinking level low |
| Qwen2.5-Omni | `Qwen2.5-Omni-7B` | `Qwen2.5-Omni-7B` | temperature 1.0, max_new_tokens 512, run locally on GPU |

TTS voice: ElevenLabs `eleven_multilingual_v2`, voice Rachel, stability 1.0, style 0.

All models received the same system prompt (`system_prompt.txt`). In the voice conditions the audio was sent without any text, and all models replied in text.

## Scripts

### `scripts/1_data_preparation/`

| Script | What it does |
|---|---|
| `01_load_labels.py` | Load the MSP-Podcast consensus labels and partition file and check their structure against the counts reported for the corpus. |
| `02_content_filter_pilot.py` | Merge labels with transcripts and apply a keyword pre-screen for personal emotional disclosure, sharing or help-seeking content. |
| `04_llm_content_tagging_full.py` | LLM-assisted screening of the full candidate pool: judge whether each utterance is suitable as an emotional support stimulus and assign a topic tag. Uses parallel requests and resumes from saved progress. |
| `05_completeness_filter.py` | LLM-assisted completeness check: keep only utterances that are semantically complete and understandable on their own. |
| `06_finalize_candidate_pool.py` | Finalise the candidate pool: exclude the overly generic "General life reflection" topic, then recheck excluded Neutral utterances and recover those with specific content. |
| `07_prepare_sampling_list.py` | Build the final sampling list: map emotion labels to negative/neutral/positive (excluding Other and Surprise) and cap the number of utterances per speaker. |
| `08_extract_audio.py` | Copy the 597 selected audio files from the corpus into a separate folder. |
| `34_table1_sample.py` | Sample description by emotion group: counts, VAD means (SD), topic distribution and speakers. |

### `scripts/2_response_generation/`

| Script | What it does |
|---|---|
| `10_run_text_modality_full.py` | Text condition, GPT-4o: send all 597 transcripts as text input and save the responses. |
| `11_run_voice_modality_full.py` | Natural voice condition, GPT (gpt-audio-2025-08-28): send all 597 original audio clips as voice input and save the responses. |
| `20_run_gemini.py` | Text and natural voice conditions for Gemini, with the same system prompt as the GPT scripts. The API key is read from the GEMINI_API_KEY environment variable. |
| `28_run_qwen.py` | Text and natural voice conditions for Qwen2.5-Omni-7B, run locally on a GPU (temperature 1.0, max_new_tokens 512, sampling on, bf16, speech output turned off), with the same system prompt as the other models. |
| `41_repeat_text_run.py` | Noise baseline: run the text condition a second time for GPT-4o and Gemini with identical settings, to estimate run-to-run variation. |
| `42_generate_tts.py` | Neutral TTS condition: synthesise all 597 transcripts with ElevenLabs (eleven_multilingual_v2, stability 1.0, style 0). File names match the original audio. The API key is read from ELEVENLABS_API_KEY. |
| `43_run_tts_voice.py` | Neutral TTS condition for GPT and Gemini: identical to the natural voice scripts except for the audio folder and output file names. |
| `44_run_qwen_new.py` | Additional Qwen2.5-Omni-7B conditions with settings identical to script 28: text run 2 (--condition text_run2) and neutral TTS voice (--condition tts_voice). |
| `48_run_voice_repeat.py` | Noise baseline for the voice conditions (GPT and Gemini): a second run of the natural voice (--condition voice_run2) or TTS voice (--condition tts_voice_run2) condition with identical settings. |
| `49_run_qwen_repeat.py` | Noise baseline for Qwen2.5-Omni-7B: a second run of the natural voice or TTS voice condition with identical settings (temperature 1.0, max_new_tokens 512). |

### `scripts/3_strategy_classification/`

| Script | What it does |
|---|---|
| `01_inspect_data.py` | Inspect the structure of ESConv.json and strategy.json before preprocessing. |
| `02_prepare_dataset.py` | Extract all supporter utterances and strategy labels from ESConv and split them into train/valid/test sets at the dialogue level (70/15/15). |
| `03_train_roberta.py` | Fine-tune the support strategy classifier (SSP-BERT) on the full ESConv dataset with a RoBERTa-large backbone, inverse-frequency class weighting, up to five epochs, and model selection by validation macro-F1. |
| `04_classify_msp_responses.py` | Label the support strategy of the GPT text and natural voice responses with the trained classifier. |
| `06_classify_other_model.py` | Label the support strategy of the Gemini or Qwen text and natural voice responses with the same classifier. Usage: python 06_classify_other_model.py gemini |
| `45_classify_new_runs.py` | Label the support strategy of the text run 2 and TTS voice responses for all three models with the same classifier (max_length 128, highest-probability label, confidence recorded). |
| `50_classify_repeat_runs.py` | Label the support strategy of the repeat-run responses with the retrained SSP-BERT classifier (max_length 128, highest-probability label, confidence recorded). |

### `scripts/4_analysis/`

| Script | What it does |
|---|---|
| `21v3_cross_model_distribution.py` | Strategy distributions for the three models and paired tests between text and voice input (Stuart-Maxwell test; exact McNemar tests with Bonferroni correction across five strategies; bootstrap CIs for each change). |
| `22v3_export_cross_model_table.py` | Export the cross-model strategy share table used in the manuscript (Word and CSV). |
| `23v2_valence_paper_fig.py` | Valence regression for each model and main strategy (y ~ Voice * Val_z, logit, cluster-robust SEs by utterance, Bonferroni x5), confidence-based robustness check, and the predicted-share figure used in the manuscript (Fig. 4). |
| `24_three_dimensions.py` | Separate logistic regressions for valence, arousal and dominance (y ~ Voice * Dim_z, cluster-robust SEs by utterance, Bonferroni x5) for each model. |
| `25v4_effect_size_paper_fig.py` | Cramer's V for input modality x strategy and emotion category x strategy (six categories), with utterance-level bootstrap CIs, and the effect size figure used in the manuscript (Fig. 3). |
| `26_length_and_controlled_valence.py` | Response length (paired Wilcoxon tests) and valence regressions adjusted for emotion category (y ~ Voice * Val_z + C(Emotion3)). |
| `26v3_emotion_composition.py` | Strategy composition by emotion category (negative, neutral, positive) for the three models. |
| `29_emotion_permutation_test.py` | Permutation test (5,000 permutations) of the association between emotion category and strategy selection for each model. |
| `29_length_controlled_cross_model.py` | Length-adjusted models: do the modality and valence effects remain after adding standardised response length as a covariate? |
| `33_gemini_reasoning.py` | Gemini reasoning with text vs. voice input: reasoning token counts (Wilcoxon) and share of responses with any reasoning (exact McNemar). |
| `36_effect_size_differences.py` | Bootstrap CIs for differences between Cramer's V values, within each model (modality vs. emotion) and between models. |
| `37_table3_long.py` | Build the valence table used in the manuscript (rows = model x strategy; unadjusted and emotion-adjusted ORs with Bonferroni-adjusted p). |
| `46_new_experiments_analysis.py` | Analysis of the additional experiments: noise baseline (two runs each of text, TTS voice and natural voice) and the neutral TTS control condition. Same tests as script 21v3. |
| `47_new_experiments_fig_table.py` | Figure and tables for the additional experiments (Fig. 5 and Supplementary Table S3). Run script 46 first. |
| `51_sentence_compliance.py` | Check compliance with the two-to-four-sentence limit in the system prompt for every condition and run. |

The scripts in `3_strategy_classification/` were run on a GPU server and read from a `../data/` folder. The trained classifier weights are too large for GitHub and are available from the corresponding author on request. ESConv is publicly available from its original authors.

## Reproducing the results

1. **Request access to MSP-Podcast.** The corpus is available to researchers under a licence agreement with the MSP Lab. This repository does not include any audio, transcripts or corpus labels.
2. **Install the packages:** `pip install -r requirements.txt`
3. **Set the API keys as environment variables** (never write them into the scripts):
   ```
   export OPENAI_API_KEY="..."
   export GEMINI_API_KEY="..."
   export ELEVENLABS_API_KEY="..."
   export ANTHROPIC_API_KEY="..."   # only for the LLM-assisted screening in 1_data_preparation
   ```
4. **Run the scripts in numerical order** from inside one working folder. Most scripts read and write CSV files in the current folder, and the response scripts can be resumed if they stop.

To reproduce only the statistical analysis, join `data/strategy_labels.csv` with the MSP-Podcast labels on `FileName`.

## Licence

Code: MIT licence (see `LICENSE`). Data in `data/`: CC BY 4.0. MSP-Podcast remains subject to its own licence.

## Citation

If you use this code or data, please cite the manuscript above. The citation will be updated once the manuscript is published.

The utterances come from the MSP-Podcast corpus. Please also cite:

> C. Busso, R. Lotfian, K. Sridhar, A. N. Salman, W.-C. Lin, L. Goncalves, S. Parthasarathy, A. R. Naini, S.-G. Leem, L. Martinez-Lucas, H.-C. Chou, and P. Mote, "The MSP-Podcast corpus," arXiv:2509.09791, Sep. 2025.

## Contact

Please open an issue in this repository.
