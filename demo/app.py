"""Demo: punctuation and capitalization restoration for five African languages.

Run from the multilingual-pnc repository root:
    $env:PYTHONPATH = "src"
    streamlit run demo/app.py

The app loads the final model from
outputs/afroxlmr_small_africa_pnc_a100_15epoch_earlystop/best.pt.
Set the PNC_CHECKPOINT environment variable to use a different checkpoint.
Everything runs locally; no internet connection is needed once the base
model is in the Hugging Face cache.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pnc.dataset import apply_case  # noqa: E402
from pnc.inference import load_checkpoint, predict_word_labels, restore_long_text  # noqa: E402


FINAL_CHECKPOINT = PROJECT_ROOT / "outputs/afroxlmr_small_africa_pnc_a100_15epoch_earlystop/best.pt"
FALLBACK_CHECKPOINT = PROJECT_ROOT / "outputs/afroxlmr_small_expanded_v1_8epoch/best.pt"
TEST_FILES = [
    PROJECT_ROOT / "data/processed/supervised_africa_pnc_canonical_v1/test.jsonl",
    PROJECT_ROOT / "data/processed/supervised_expanded_v1/test.jsonl",  # identical test split
]
MARKS = {"O": "", "COMMA": ",", "PERIOD": ".", "QUESTION": "?", "EXCLAMATION": "!", "COLON": ":", "SEMICOLON": ";"}

# Held-out test records (never seen in training). Only IDs are stored here; the
# text is read from the local test file, so no data is committed with the code.
EXAMPLES = {
    "Igbo": [
        ("Short text", "ibo_domain_00604298"),
        ("Science text", "ibo_domain_00696611"),
    ],
    "Kinyarwanda": [
        ("Spoken description of a farm", "kin_agriculture_006449"),
        ("Public advice", "kin_finance_000947"),
    ],
    "Nigerian Pidgin": [
        ("News", "pcm_general_news_2811"),
        ("Health news", "pcm_health_0440"),
        ("Transcribed conversation (speech)", "pcm_conversation_0348"),
    ],
    "Swahili": [
        ("Health text", "swa_domain_01855832"),
        ("Short text", "swa_domain_01327994"),
    ],
    "Yoruba": [
        ("Biography", "yor_yankari_00046969"),
        ("Culture", "yor_yankari_00045864"),
    ],
}
TEST_SCORES = {"Capital letters": 0.88, "Full stops": 0.86, "Question marks": 0.59, "Commas": 0.57}


def resolve_checkpoint() -> tuple[Path, bool]:
    override = os.environ.get("PNC_CHECKPOINT")
    if override:
        return Path(override), True
    if FINAL_CHECKPOINT.exists():
        return FINAL_CHECKPOINT, True
    return FALLBACK_CHECKPOINT, False


@st.cache_resource(show_spinner="Loading the punctuation model...")
def load_model(checkpoint_path: str):
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return load_checkpoint(path)


@st.cache_data(show_spinner=False)
def load_examples() -> dict[str, dict]:
    wanted = {record_id for items in EXAMPLES.values() for _, record_id in items}
    for path in TEST_FILES:
        if not path.exists():
            continue
        found = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record["id"] in wanted:
                    found[record["id"]] = record
        return found
    return {}


def word_html(text: str, differs: bool, original: str = "") -> str:
    escaped = html.escape(text)
    if not differs:
        return escaped
    title = html.escape(f"Original: {original}")
    return f'<span title="{title}" style="background:#ffe0c7;border-radius:4px;padding:1px 3px;">{escaped}</span>'


def text_block(content: str) -> str:
    return (
        '<div style="font-size:1.15rem;line-height:1.9;padding:14px 18px;border:1px solid #e3e3e3;'
        f'border-radius:8px;background:#fafafa;">{content}</div>'
    )


# ----------------------------------------------------------------------------- page
st.set_page_config(page_title="Punctuation & Capitalization for African Languages", page_icon="✍️", layout="wide")
checkpoint, is_final = resolve_checkpoint()

st.markdown("# ✍️ Punctuation & capitalization for African languages")
st.markdown(
    "Speech recognition produces lower-case text with no punctuation. This model puts the "
    "**full stops, commas, question marks and capital letters** back, for **Igbo, Kinyarwanda, "
    "Nigerian Pidgin, Swahili and Yoruba**, before the text goes to the domain classifier."
)
st.caption("Speech → speech recognition → **punctuation & capitalization** → domain classifier → answer")

with st.sidebar:
    st.header("About the model")
    st.write("One shared model (AfroXLMR-small) for all five languages, trained on 323,534 examples.")
    st.write("**Test-set scores** (0 to 1, higher is better):")
    for name, value in TEST_SCORES.items():
        st.write(f"- {name}: **{value:.2f}**")
    st.caption("Measured on 6,051 held-out examples the model never saw in training. Runs fully offline.")
    st.divider()
    st.caption(f"Checkpoint: `{checkpoint.relative_to(PROJECT_ROOT) if checkpoint.is_relative_to(PROJECT_ROOT) else checkpoint}`")

if not is_final:
    st.warning(
        "The final model was not found, so the older 8-epoch model is loaded. Download `best.pt` into "
        "`outputs/afroxlmr_small_africa_pnc_a100_15epoch_earlystop/` to use the final model."
    )

try:
    tokenizer, model, config, device = load_model(str(checkpoint))
except (FileNotFoundError, OSError, RuntimeError) as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

examples_tab, own_text_tab = st.tabs(["Examples from the test set", "Try your own text"])

# ----------------------------------------------------------------------------- examples
with examples_tab:
    records = load_examples()
    if not records:
        st.info("The test file was not found under `data/processed/`, so examples are unavailable. Use **Try your own text**.")
    else:
        left, right = st.columns(2)
        language = left.selectbox("Language", list(EXAMPLES))
        options = [(label, rid) for label, rid in EXAMPLES[language] if rid in records]
        label = right.selectbox("Example", [label for label, _ in options])
        record = records[dict(options)[label]]

        words = record["input_words"]
        gold_punct, gold_case = record["punctuation_labels"], record["case_labels"]
        pred_punct, pred_case = predict_word_labels(words, tokenizer, model, config, device)

        st.markdown("**1. Input**: what speech recognition gives us")
        st.markdown(text_block(html.escape(" ".join(words))), unsafe_allow_html=True)

        restored, original = [], []
        for word, pp, pc, gp, gc, source_word in zip(words, pred_punct, pred_case, gold_punct, gold_case, record["words"]):
            predicted_token = apply_case(word, pc) + MARKS[pp]
            original_token = source_word + MARKS[gp]
            restored.append(word_html(predicted_token, predicted_token != original_token, original_token))
            original.append(html.escape(original_token))

        st.markdown("**2. Restored by the model**")
        st.markdown(text_block(" ".join(restored)), unsafe_allow_html=True)
        st.caption("Highlighted words differ from the original (hover to see it). Some differences are equally valid punctuation.")

        st.markdown("**3. Original text**: how it was actually written")
        st.markdown(text_block(" ".join(original)), unsafe_allow_html=True)

        gold_marks = sum(label != "O" for label in gold_punct)
        matched_marks = sum(g != "O" and g == p for g, p in zip(gold_punct, pred_punct))
        extra_marks = sum(p != "O" and g == "O" for g, p in zip(gold_punct, pred_punct))
        case_right = sum(g == p for g, p in zip(gold_case, pred_case))
        a, b, c = st.columns(3)
        a.metric("Punctuation marks restored", f"{matched_marks} of {gold_marks}")
        b.metric("Extra marks added", extra_marks)
        c.metric("Words with correct capitalization", f"{case_right} of {len(words)}")
        st.caption(f"Source: {record.get('source_dataset', 'unknown')}. This example is from the held-out test set.")

# ----------------------------------------------------------------------------- own text
with own_text_tab:
    st.write("Paste or type text in any of the five languages. Punctuation and capitals you include are removed first.")
    text = st.text_area("Text", height=180, placeholder="paste lower-case text without punctuation...", key="own_text")
    if st.button("Restore punctuation and capitals", type="primary"):
        try:
            result = restore_long_text(text, tokenizer, model, config, device)
        except (RuntimeError, ValueError) as error:
            st.error(str(error))
        else:
            st.markdown("**Restored text**")
            st.markdown(text_block(html.escape(str(result["restored_text"]))), unsafe_allow_html=True)
            st.caption(f"{len(result['input_words'])} words processed on {device.type.upper()}.")
            with st.expander("Word-by-word predictions"):
                st.dataframe(
                    {
                        "Word": result["input_words"],
                        "Punctuation after word": result["punctuation_labels"],
                        "Capitalization": result["case_labels"],
                    },
                    hide_index=True,
                )
