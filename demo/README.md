# PnC demo

A local Streamlit app that restores punctuation and capital letters for Igbo,
Kinyarwanda, Nigerian Pidgin, Swahili and Yoruba using the final model
(AfroXLMR-small, early stopping). It runs fully offline on CPU.

## One-time setup

1. Download the final checkpoint from Google Drive:
   `MyDrive/colab_transfer/outputs/afroxlmr_small_africa_pnc_a100_15epoch_earlystop/best.pt`
   (about 560 MB) and save it locally as:
   `outputs/afroxlmr_small_africa_pnc_a100_15epoch_earlystop/best.pt`
2. Make sure the test data is present at
   `data/processed/supervised_africa_pnc_canonical_v1/test.jsonl`
   (or `data/processed/supervised_expanded_v1/test.jsonl`, the same test set).
   The examples are read from it; nothing is downloaded.
3. The base model `Davlan/afro-xlmr-small` must already be in the Hugging Face
   cache. It is if the old demo or training has run on this machine.

## Run

From the `multilingual-pnc` root:

```powershell
conda activate idlf26
$env:PYTHONPATH = "src"
streamlit run demo/app.py
```

If the final checkpoint is missing, the app falls back to the 8-epoch model and
shows a warning. To use any other checkpoint, set
`$env:PNC_CHECKPOINT = "path\to\best.pt"` before starting it.

## What it shows

- **Examples from the test set**: 11 held-out examples (two per language, plus
  a Pidgin speech transcript). Each shows the input as speech recognition would
  give it, the model's restored text, and the original. Words that differ from
  the original are highlighted (hover to see the original), with counts of
  marks restored, extra marks added and correct capitalization.
- **Try your own text**: paste any length of text. Long input is split into
  pieces exactly as in training, so there is no word limit.
- The sidebar gives the test-set scores in plain language.

## Presenting

Suggested order: one written example (for example Swahili, "Health text"),
then the Pidgin speech transcript to show where the model is weaker, then
paste a sentence from the audience into **Try your own text**. Some
highlighted differences are equally valid punctuation choices; say so if
asked.
