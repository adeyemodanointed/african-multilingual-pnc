# Multilingual African Punctuation and Capitalization Restoration

A shared multilingual system that restores punctuation and word casing for **Igbo**, **Kinyarwanda**, **Nigerian Pidgin**, **Swahili**, and **Yoruba**.

It is one component of an offline spoken information pipeline:

> speech / ASR transcript → punctuation and capitalization restoration → domain classification → local, grounded answer

![Architecture of the implemented PnC model](docs/figures/pnc-implementation-architecture.svg)

## Current result

One shared model restores punctuation and casing for all five languages. The final model fine-tunes `Davlan/afro-xlmr-small` on 323,534 quality-filtered training records and is selected by early stopping on the development set (best at epoch 6 of 9). All results are on the same frozen held-out test set (6,051 records, 158,165 words). Intervals are 95% bootstrap intervals over test records.

| Model | Training records | Major punctuation (comma/period/question) | Comma | Period | Question | Casing |
|---|---:|---:|---:|---:|---:|---:|
| AfroXLMR-small, 8 epochs | 48,055 | 0.638 | 0.545 | 0.844 | 0.526 | 0.874 |
| **AfroXLMR-small, early stopping (final)** | 323,534 | **0.673** [0.654, 0.692] | 0.570 | 0.860 | 0.588 | **0.884** [0.870, 0.897] |
| AfroXLMR-base, early stopping | 323,534 | 0.677 [0.660, 0.695] | 0.579 | 0.863 | 0.588 | 0.874 [0.859, 0.889] |

*Major punctuation* is the macro-F1 over comma, period and question mark, read from the model's 7-label predictions. Earlier versions of this README reported macro-F1 over all six marks (`macro_f1_non_o`, the checkpoint-selection metric); for the final model that score is 0.509 [0.490, 0.528] (8-epoch run: 0.491). It is no longer the headline because colon, exclamation and semicolon have few test examples and the colon count is dominated by a single Yoruba source. In the 4-label setup used in most punctuation papers (exclamation and semicolon counted as period, colon as comma) the final model scores 0.677 macro-F1 and 0.695 micro-F1. About 29% of test records are restored entirely correctly.

### What the comparisons show

- **More data plus enough training helped.** Moving from 48,055 to 323,534 training records and training until the development score stopped improving raised major-punctuation F1 from 0.638 to 0.673, with gains on every language's commas.
- **A larger encoder did not.** AfroXLMR-base, trained with the same data and settings, is statistically level with small on major punctuation (difference +0.004 [-0.012, +0.018]). It is slightly better on commas (+0.008 [+0.002, +0.015]) and slightly worse on casing (-0.009 [-0.021, +0.002]). Small is kept as the final model: the same quality at roughly half the size and twice the speed. Base peaked at epoch 3, which suggests the shared learning rate (3e-5, no warm-up) is too high for it; tuning it is left for future work.

### Results by language (final model)

| Language | Test records | Comma F1 | Period F1 | Casing macro-F1 |
|---|---:|---:|---:|---:|
| Igbo | 1,400 | 0.586 | 0.921 | 0.903 |
| Kinyarwanda | 1,891 | 0.585 | 0.863 | 0.893 |
| Nigerian Pidgin | 511 | 0.564 | 0.791 | 0.923 |
| Swahili | 1,477 | 0.555 | 0.920 | 0.836 |
| Yoruba | 772 | 0.520 | 0.790 | 0.881 |

Question marks are not compared per language: the test set has 1 in Kinyarwanda and 11 in Yoruba.

### Results by source

Scores vary as much between sources as between languages:

- **Transcribed speech is hardest.** The Naija Spoken Corpus (`ud_naija_nsc`, Pidgin transcripts) has the lowest period F1 of any source: 0.611 (base: 0.655), against 0.79 to 0.96 for written sources. It is only 46 records, but it supports treating the clean-text scores as optimistic for ASR output.
- **Yoruba results describe one source.** All Yoruba test data comes from ACFLP (comma 0.520, period 0.790), so Yoruba scores cannot yet be separated from that source's conventions. ACFLP also accounts for most test colons.
- **Web sources differ.** Igbo and Swahili periods reach about 0.95 on FineWeb-2 and HPLT but about 0.83 to 0.85 on MADLAD-400. Long Pidgin news articles (`masakhanews_pcm`, period 0.785) are harder than short Pidgin sentences (`mafand_en_pcm`, 0.956).

> These are clean-text restoration results: input text is deterministically lower-cased and stripped of punctuation. The project does not claim performance on real ASR output or a downstream domain-classification improvement.

## Data

The final model uses the frozen development and test sets of `supervised_expanded_v1` and an enlarged training set built from it (`supervised_africa_pnc_canonical_v1`).

### Initial supervised set (`supervised_expanded_v1`)

Raw corpora, model checkpoints, and generated predictions are kept local and excluded from version control. This set supplied the frozen development and test data for every reported result, and the training data for the 8-epoch run.

| Stage | Records | What happened |
|---|---:|---|
| Raw source records screened | 9,122,890 | Five language-specific corpora were checked for length, casing, terminal punctuation, and control characters. |
| Strict candidates selected | 87,330 | Deterministic, language-balanced selection; source caps made the first experiment manageable. |
| Losslessly reconstructible records | 60,085 | Retained only when word, punctuation, and case labels recreated the reference text exactly. |
| Training records | **48,055** | Training data for the 8-epoch run; extended below for the final model. |
| Development records | 5,979 | Used to select the best checkpoint. |
| Held-out test records | 6,051 | Used for the reported score. |

With the AfroXLMR-small tokenizer, the test partition produced 6,621 token-aware chunks. The length audit found **zero over-budget chunks**, so labels were not silently dropped through truncation.

### Records by language

| Language | Strict candidates | Accepted supervision | Train | Dev | Test |
|---|---:|---:|---:|---:|---:|
| Igbo | 20,000 | 14,297 | 11,460 | 1,437 | 1,400 |
| Kinyarwanda | 20,000 | 18,809 | 15,037 | 1,881 | 1,891 |
| Nigerian Pidgin | 10,871 | 5,135 | 4,094 | 530 | 511 |
| Swahili | 20,000 | 14,514 | 11,628 | 1,409 | 1,477 |
| Yoruba | 16,459 | 7,330 | 5,836 | 722 | 772 |
| **Total** | **87,330** | **60,085** | **48,055** | **5,979** | **6,051** |

### Data cleaning and label quality

Raw text is never overwritten. The pipeline normalizes Unicode and whitespace while preserving language-specific characters. A record is accepted only when its labels round-trip exactly to the reference text.

This excludes malformed rows such as unsupported mixed casing, punctuation-only tokens, embedded punctuation that the current label scheme cannot represent safely, and unresolved reconstruction mismatches. The result is a smaller but reproducible quality-controlled training set.

### Expansion to the final training set

The final model keeps the development and test files above byte-for-byte and enlarges only the training split. Candidates come from the five canonical all-domain web exports of the shared African PnC corpus (general, agriculture, finance, law, health and telecommunications) and the Bible exports for Igbo, Pidgin, Swahili and Yoruba. Each was filtered with the same lossless-label rules, and any text overlapping the frozen development or test sets was excluded. See [RUN_AFRICA_PNC_CANONICAL_EXPANSION.md](RUN_AFRICA_PNC_CANONICAL_EXPANSION.md).

| Language | Original train | Added | Final train |
|---|---:|---:|---:|
| Igbo | 11,460 | 69,456 | 80,916 |
| Kinyarwanda | 15,037 | 50,000 | 65,037 |
| Nigerian Pidgin | 4,094 | 20,380 | 24,474 |
| Swahili | 11,628 | 67,941 | 79,569 |
| Yoruba | 5,836 | 67,702 | 73,538 |
| **Total** | **48,055** | **275,479** | **323,534** |

### How the splits were made

Records were assigned to train, development and test by a seeded hash of their record ID, because the sources provide no document IDs. The split is therefore by record rather than by document. Exact-text overlap between the added training data and the frozen evaluation sets was removed, but near-duplicate text from overlapping web crawls (for example FineWeb-2, HPLT and MADLAD-400) may still appear on both sides, which could make the test scores slightly optimistic.

## Implementation

- **Encoder:** `Davlan/afro-xlmr-small`, fine-tuned as one shared multilingual encoder.
- **Input:** lower-cased, punctuation-free words derived separately from the original reference.
- **Punctuation head:** `O`, comma, period, question, exclamation, colon, and semicolon.
- **Capitalization head:** lower, title, and upper case.
- **Imbalance handling:** focal loss for punctuation.
- **Language balance:** language-balanced sampling.
- **Length handling:** token-aware chunks bounded to 128 tokens at word boundaries.
- **Checkpoint selection:** development punctuation macro-F1 excluding `O`.
- **Final training settings:** batch 16 with 2 accumulation steps (32 effective), learning rate 3e-5 with linear decay, up to 15 epochs with early stopping (patience 3, minimum improvement 0.001), seed 42, on an A100.

## Reproducing the final model

```powershell
conda activate idlf26
python -m pip install -r requirements-train.txt
$env:PYTHONPATH = "src"

python scripts\train_baseline.py `
  --config configs\afroxlmr_small_africa_pnc_a100.json `
  --epochs 15 `
  --early-stopping-patience 3 `
  --early-stopping-min-delta 0.001 `
  --data-dir data\processed\supervised_africa_pnc_canonical_v1 `
  --output-dir outputs\afroxlmr_small_africa_pnc_a100_15epoch_earlystop
```

The AfroXLMR-base comparison uses `configs\afroxlmr_base_africa_pnc_a100.json` with the same arguments. Both were trained on Colab from a clone of this repository, with the data unzipped into `data/processed/`.

The demo (`demo/app.py`) still loads the 8-epoch checkpoint. To use the final model, place its `best.pt` locally and update `CHECKPOINT` in the app.

## Evaluating checkpoints

Evaluation is split into two steps so the same scorer can be used for any
system run on the frozen test set (this model, other published models, or
streaming-ASR simulations).

```powershell
# 1. Word-level predictions for a saved checkpoint
python scripts\predict_checkpoint.py `
  --checkpoint outputs\<run>\best.pt `
  --data-dir data\processed\supervised_africa_pnc_canonical_v1 `
  --split test `
  --output outputs\<run>\predictions_test.jsonl

# 2. Score one or more prediction files; the first is the reference
python scripts\score_predictions.py `
  --predictions outputs\small\predictions_test.jsonl outputs\base\predictions_test.jsonl `
  --names small base `
  --output-dir reports\small_vs_base `
  --check-metrics outputs\small\metrics.json outputs\base\metrics.json
```

The report gives:

- **Major punctuation**: macro-F1 over comma, period and question mark, read
  directly from the 7-label predictions. This is the main punctuation score.
- **All six marks**: the training metric (`macro_f1_non_o`), kept for
  continuity.
- **4-label (mapped)**: exclamation and semicolon counted as period, colon as
  comma, in both gold and prediction, the setup used in most punctuation
  papers. Reported as macro-F1 and micro-F1.
- Casing F1, share of records fully correct, per-language and per-source
  results.
- 95% bootstrap intervals over test records, and a paired bootstrap for each
  system against the first.

`--check-metrics` confirms that the scorer reproduces the scores saved in each
run's `metrics.json`. The Colab workflow for training AfroXLMR-base and
evaluating it against the small model is in
`notebooks/run_base_and_evaluate.ipynb`.

## Auditing punctuation coverage and ASR chunk boundaries

Before adding new training data or claiming streaming-ASR behaviour, audit the labels already available in the frozen corpus:

```powershell
python scripts\audit_punctuation_inventory.py `
  --data-dir data\processed\supervised_expanded_v1

python scripts\audit_chunk_start_capitalization.py `
  --config configs\afroxlmr_small_expanded_v1_8epoch.json `
  --data-dir data\processed\supervised_expanded_v1
```

The punctuation inventory reports each label's count and percentage by language and split, in JSON, CSV, and Markdown. This distinguishes a label that the model missed from a label that was absent or too rare to learn.

The capitalization audit reports the ground-truth case labels at token-aware chunk starts. A chunk can start in the middle of a sentence, so the model is exposed to `LOWER` labels at some chunk starts rather than being trained to capitalize every first position.

The current demo restores one input of up to 96 words and does not yet preserve context between separate ASR packets. For streaming ASR, retain a rolling context window and delay commitment of the final few words; do not restore each packet independently or force-capitalize its first word.

## Limitations

- **Clean text, not speech.** Inputs are written text with punctuation and casing removed. The only transcribed speech in the test set (46 Pidgin records) scores markedly lower, so real ASR output should be expected to be harder.
- **Record-level split.** Train and test come from the same sources and were split by record, not by document. A test set from sources never seen in training is needed to measure generalization.
- **Single Yoruba source.** All Yoruba evaluation data comes from ACFLP, so Yoruba results may reflect that source's conventions, including its unusually frequent colons.
- **Rare marks.** The test set has 204 question marks, 135 exclamation marks and 92 semicolons in total (1 question mark in Kinyarwanda). Exclamation (F1 0.282) and semicolon (0.072) remain weak, and per-language scores for rare marks are not reliable.
- **Excluded text.** Records with mixed-case words (for example "iPhone") or punctuation the label scheme cannot represent were excluded, so the model has not learned to handle them.
- **One seed.** Each configuration was trained once (seed 42). Bootstrap intervals cover test-set sampling, not training variability.
- **Bible text in training.** The expansion includes Bible verses for four languages. Their effect has not been isolated, and the licence of each translation should be checked before any redistribution of the data.
- **No downstream evaluation yet.** A comparison of raw versus PnC-restored ASR text in the domain classifier is needed before claiming a benefit to classification or spoken QA.
- Raw data, model weights, outputs and credentials are intentionally not committed.

## Future work

- Evaluate on held-out sources and on real ASR transcripts for each language.
- Ablations: training without the Bible text, punctuation-only training, and one shared model against separate per-language models.
- Tune AfroXLMR-base (lower learning rate with warm-up) and train the final configuration with several seeds.
- Streaming restoration with rolling context between ASR segments.
- Yoruba diacritic restoration, language-aware tokenization and code-switching, as planned in `MULTILINGUAL_PNC_EXECUTION_PLAN.md`.

## References

- Alam, T., Khan, A., & Alam, F. (2020). *Punctuation Restoration using Transformer Models for High- and Low-Resource Languages*.
- Courtland, M., Faulkner, A., & McElvain, G. (2020). *Efficient Automatic Punctuation Restoration Using Bidirectional Transformers with Robust Inference*.
- Alabi, J. O., Adelani, D. I., Mosbach, M., & Klakow, D. (2022). *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning*.
