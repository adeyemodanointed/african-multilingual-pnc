"""Write word-level PnC predictions for a saved checkpoint.

The output is one JSON line per source record, holding the gold and predicted
punctuation and case labels for every word. It is scored separately by
``scripts/score_predictions.py``, so the same scorer can be used for this
model, for other systems run on the same test set, and for streaming tests.

Prediction follows the training evaluation exactly: records are split into
token-aware chunks of at most ``max_length`` tokens at word boundaries, and the
label of each word is read from its first subword.

Example::

    PYTHONPATH=src python scripts/predict_checkpoint.py \
        --checkpoint outputs/run/best.pt \
        --data-dir data/processed/supervised_africa_pnc_canonical_v1 \
        --split test \
        --output outputs/run/predictions_test.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from pnc.model import build_multitask_model
from pnc.training import chunk_record_to_token_limit


def read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def chunk_start(chunk_id: str) -> int:
    return int(chunk_id.rsplit(":", 1)[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--system-name", default=None, help="Label stored with the predictions (default: checkpoint folder name).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    punct_labels = config["punctuation_labels"]
    case_labels = config["case_labels"]
    system_name = args.system_name or args.checkpoint.parent.name

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True, token=False)
    model = build_multitask_model(config["model_name"], len(punct_labels), len(case_labels))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    records = read_jsonl(args.data_dir / f"{args.split}.jsonl")
    chunks: list[dict[str, object]] = []
    for record_index, record in enumerate(tqdm(records, desc="Chunking", unit="record", dynamic_ncols=True)):
        for chunk in chunk_record_to_token_limit(record, tokenizer, config["max_length"]):
            chunk["record_index"] = record_index
            chunks.append(chunk)

    predicted_punct = [[None] * len(record["words"]) for record in records]
    predicted_case = [[None] * len(record["words"]) for record in records]
    # Full precision, as in the evaluation inside train_baseline.py, so the
    # scores reproduce metrics.json exactly.
    with torch.no_grad():
        for start in tqdm(range(0, len(chunks), args.batch_size), desc=f"Predicting {system_name}", unit="batch", dynamic_ncols=True):
            batch = chunks[start : start + args.batch_size]
            encoded = tokenizer(
                [item["input_words"] for item in batch],
                is_split_into_words=True,
                truncation=False,
                padding=True,
                return_tensors="pt",
            )
            if encoded["input_ids"].shape[1] > config["max_length"]:
                raise ValueError(f"Chunk exceeds {config['max_length']} tokens; chunking is inconsistent.")
            inputs = {key: value.to(device) for key, value in encoded.items()}
            punct_logits, case_logits = model(**inputs)
            punct_ids = punct_logits.argmax(-1).cpu().tolist()
            case_ids = case_logits.argmax(-1).cpu().tolist()
            for batch_index, item in enumerate(batch):
                offset = chunk_start(str(item["id"]))
                previous = None
                for token_index, word_id in enumerate(encoded.word_ids(batch_index=batch_index)):
                    if word_id is None or word_id == previous:
                        previous = word_id
                        continue
                    record_index = item["record_index"]
                    predicted_punct[record_index][offset + word_id] = punct_labels[punct_ids[batch_index][token_index]]
                    predicted_case[record_index][offset + word_id] = case_labels[case_ids[batch_index][token_index]]
                    previous = word_id

    args.output.parent.mkdir(parents=True, exist_ok=True)
    missing = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for record, punct, casing in zip(records, predicted_punct, predicted_case, strict=True):
            missing += sum(label is None for label in punct)
            handle.write(json.dumps({
                "id": record["id"],
                "language": record["language"],
                "source_dataset": record.get("source_dataset", ""),
                "system": system_name,
                "words": record["input_words"],
                "gold_punctuation": record["punctuation_labels"],
                "pred_punctuation": punct,
                "gold_case": record["case_labels"],
                "pred_case": casing,
            }, ensure_ascii=False) + "\n")
    if missing:
        raise RuntimeError(f"{missing} words received no prediction; check token alignment.")
    print(f"Wrote {len(records):,} records ({sum(len(r['words']) for r in records):,} words) to {args.output}")


if __name__ == "__main__":
    main()
