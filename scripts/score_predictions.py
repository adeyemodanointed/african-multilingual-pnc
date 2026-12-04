"""Score word-level PnC predictions, with bootstrap confidence intervals.

Reads one or more prediction files written by ``scripts/predict_checkpoint.py``
(one JSON line per record with gold and predicted labels) and reports:

* ``all7``   - the six punctuation marks plus ``O``, as in training. Its
               ``macro_f1_non_o`` reproduces ``metrics.json``.
* ``core3``  - comma, period and question mark, read from the same 7-label
               predictions (no relabelling). Their macro-F1 is the headline
               "major punctuation" score.
* ``mapped4``- the common 4-label setup used in most punctuation papers:
               exclamation and semicolon count as PERIOD, colon counts as
               COMMA, in both gold and prediction. Reported as macro-F1 over
               COMMA/PERIOD/QUESTION and as micro-F1 over all marks.
* ``comma_period`` - macro-F1 over comma and period only. Per language and
               per source, the "major" score falls back to this when a group
               has fewer than ``--min-question-support`` question marks
               (default 30), because one or two question marks would otherwise
               swing the average (Kinyarwanda has a single test question mark).
* ``case``   - LOWER / TITLE / UPPER F1 and their macro-F1.
* ``exact``  - share of records whose punctuation and case are entirely right.

Results are given overall, by language and by source dataset. Confidence
intervals come from a bootstrap over test records (not words), so words from
the same record are kept together. With two or more files, every later system
is compared with the first using a paired bootstrap on the same resamples.

Example::

    python scripts/score_predictions.py \
        --predictions small/predictions_test.jsonl base/predictions_test.jsonl \
        --names small base \
        --output-dir reports/small_vs_base \
        --check-metrics small/metrics.json base/metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PUNCT = ["O", "COMMA", "PERIOD", "QUESTION", "EXCLAMATION", "COLON", "SEMICOLON"]
CASE = ["LOWER", "TITLE", "UPPER"]
MAP4 = {"O": "O", "COMMA": "COMMA", "PERIOD": "PERIOD", "QUESTION": "QUESTION",
        "EXCLAMATION": "PERIOD", "SEMICOLON": "PERIOD", "COLON": "COMMA"}
PUNCT4 = ["O", "COMMA", "PERIOD", "QUESTION"]
CORE3 = ["COMMA", "PERIOD", "QUESTION"]
MIN_QUESTION_SUPPORT = 30

# Metrics that get bootstrap intervals and paired comparisons.
KEY_METRICS = [
    "core3_macro_f1", "comma_period_macro_f1", "comma_f1", "period_f1", "question_f1",
    "all7_macro_f1_non_o", "mapped4_macro_f1", "mapped4_micro_f1",
    "case_macro_f1", "exact_match",
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def record_counts(gold: list[str], pred: list[str], labels: list[str]) -> np.ndarray:
    """Return a [3, n_labels] array of true positives, false positives, false negatives."""
    index = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((3, len(labels)), dtype=np.int64)
    for g, p in zip(gold, pred, strict=True):
        gi, pi = index[g], index[p]
        if gi == pi:
            counts[0, gi] += 1
        else:
            counts[1, pi] += 1
            counts[2, gi] += 1
    return counts


class SystemCounts:
    """Per-record count arrays for one system, so any subset can be re-summed quickly."""

    def __init__(self, records: list[dict]):
        self.ids = [r["id"] for r in records]
        self.languages = np.array([r["language"] for r in records])
        self.sources = np.array([r.get("source_dataset", "") or "unknown" for r in records])
        self.punct7 = np.stack([record_counts(r["gold_punctuation"], r["pred_punctuation"], PUNCT) for r in records])
        self.punct4 = np.stack([
            record_counts([MAP4[g] for g in r["gold_punctuation"]], [MAP4[p] for p in r["pred_punctuation"]], PUNCT4)
            for r in records
        ])
        self.case = np.stack([record_counts(r["gold_case"], r["pred_case"], CASE) for r in records])
        self.exact = np.array([
            float(r["gold_punctuation"] == r["pred_punctuation"] and r["gold_case"] == r["pred_case"])
            for r in records
        ])
        self.words = np.array([len(r["gold_punctuation"]) for r in records])


def f1_parts(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)
    return f1, tp + fn


def macro(f1, support, columns):
    """Macro-F1 over the given label columns that have support (works on [..., labels] arrays)."""
    f1, support = f1[..., columns], support[..., columns]
    present = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(present.sum(-1) > 0, (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), 0.0)


def metrics_from_sums(p7, p4, case, exact_sum, n_records):
    """Compute all metrics from summed counts. Inputs may carry a leading bootstrap axis."""
    f7, s7 = f1_parts(p7[..., 0, :], p7[..., 1, :], p7[..., 2, :])
    f4, s4 = f1_parts(p4[..., 0, :], p4[..., 1, :], p4[..., 2, :])
    fc, sc = f1_parts(case[..., 0, :], case[..., 1, :], case[..., 2, :])
    core = [PUNCT.index(label) for label in CORE3]
    # Micro-F1 over marks in the 4-label view: a mark counts only if right at the right word.
    tp4 = p4[..., 0, 1:].sum(-1)
    fp4 = p4[..., 1, 1:].sum(-1)
    fn4 = p4[..., 2, 1:].sum(-1)
    micro4, _ = f1_parts(tp4, fp4, fn4)
    out = {
        "core3_macro_f1": macro(f7, s7, core),
        "comma_period_macro_f1": macro(f7, s7, core[:2]),
        "comma_f1": f7[..., PUNCT.index("COMMA")],
        "period_f1": f7[..., PUNCT.index("PERIOD")],
        "question_f1": f7[..., PUNCT.index("QUESTION")],
        "all7_macro_f1_non_o": macro(f7, s7, list(range(1, len(PUNCT)))),
        "mapped4_macro_f1": macro(f4, s4, [1, 2, 3]),
        "mapped4_micro_f1": micro4,
        "case_macro_f1": macro(fc, sc, list(range(len(CASE)))),
        "exact_match": exact_sum / np.maximum(n_records, 1),
    }
    detail = {
        "all7_per_class": {label: (f7[..., i], s7[..., i]) for i, label in enumerate(PUNCT)},
        "mapped4_per_class": {label: (f4[..., i], s4[..., i]) for i, label in enumerate(PUNCT4)},
        "case_per_class": {label: (fc[..., i], sc[..., i]) for i, label in enumerate(CASE)},
    }
    return out, detail


def point_metrics(system: SystemCounts, mask: np.ndarray) -> dict:
    out, detail = metrics_from_sums(
        system.punct7[mask].sum(0), system.punct4[mask].sum(0), system.case[mask].sum(0),
        system.exact[mask].sum(), mask.sum(),
    )
    result = {key: float(value) for key, value in out.items()}
    for group, values in detail.items():
        result[group] = {label: {"f1": float(f), "support": int(s)} for label, (f, s) in values.items()}
    result["records"] = int(mask.sum())
    result["words"] = int(system.words[mask].sum())
    return result


def bootstrap_weights(n_records: int, mask: np.ndarray, iterations: int, rng: np.random.Generator) -> np.ndarray:
    """Resample records within the mask with replacement.

    Returns an [iterations, n_records] matrix holding how often each record was
    drawn, so summed counts are a single matrix product (no huge index arrays).
    """
    pool = np.flatnonzero(mask)
    weights = np.zeros((iterations, n_records), dtype=np.float64)
    for row in range(iterations):
        drawn = rng.choice(pool, size=pool.size, replace=True)
        weights[row] = np.bincount(drawn, minlength=n_records)
    return weights


def weighted_sum(weights: np.ndarray, counts: np.ndarray) -> np.ndarray:
    flat = counts.reshape(counts.shape[0], -1).astype(np.float64)
    return (weights @ flat).reshape((weights.shape[0],) + counts.shape[1:])


def bootstrap_metrics(system: SystemCounts, weights: np.ndarray) -> dict:
    out, _ = metrics_from_sums(
        weighted_sum(weights, system.punct7),
        weighted_sum(weights, system.punct4),
        weighted_sum(weights, system.case),
        weights @ system.exact,
        weights[0].sum(),
    )
    return out


def interval(values: np.ndarray) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def score(systems: dict[str, SystemCounts], iterations: int, seed: int) -> dict:
    names = list(systems)
    first = systems[names[0]]
    for name in names[1:]:
        if systems[name].ids != first.ids:
            raise ValueError(f"{name} does not cover the same records in the same order as {names[0]}.")

    rng = np.random.default_rng(seed)
    everything = np.ones(len(first.ids), dtype=bool)
    groups = {"overall": everything}
    for language in sorted(set(first.languages)):
        groups[f"language:{language}"] = first.languages == language

    report = {"systems": names, "bootstrap_iterations": iterations, "seed": seed, "groups": {}}
    for group, mask in groups.items():
        weights = bootstrap_weights(len(first.ids), mask, iterations, rng)
        group_report = {"systems": {}, "comparisons": {}}
        boot = {name: bootstrap_metrics(systems[name], weights) for name in names}
        for name in names:
            point = point_metrics(systems[name], mask)
            point["ci95"] = {key: interval(boot[name][key]) for key in KEY_METRICS}
            group_report["systems"][name] = point
        for name in names[1:]:
            comparison = {}
            for key in KEY_METRICS:
                diff = boot[name][key] - boot[names[0]][key]
                comparison[key] = {
                    "difference": group_report["systems"][name][key] - group_report["systems"][names[0]][key],
                    "ci95": interval(diff),
                    "p_not_better": float((diff <= 0).mean()),
                }
            group_report["comparisons"][f"{name}_minus_{names[0]}"] = comparison
        report["groups"][group] = group_report

    by_source = defaultdict(dict)
    for name in names:
        system = systems[name]
        for source in sorted(set(system.sources)):
            mask = system.sources == source
            point = point_metrics(system, mask)
            language = sorted(set(system.languages[mask]))
            by_source[source][name] = {
                "language": ",".join(language),
                "records": point["records"],
                "words": point["words"],
                "core3_macro_f1": point["core3_macro_f1"],
                "comma_period_macro_f1": point["comma_period_macro_f1"],
                "question_support": point["all7_per_class"]["QUESTION"]["support"],
                "comma_f1": point["comma_f1"],
                "period_f1": point["period_f1"],
                "case_macro_f1": point["case_macro_f1"],
            }
    report["by_source"] = by_source
    return report


def check_against_metrics(system: SystemCounts, metrics_path: Path, name: str) -> str:
    """Compare the 7-label test scores with those saved by train_baseline.py."""
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))["test"]
    point = point_metrics(system, np.ones(len(system.ids), dtype=bool))
    ours = [point["all7_per_class"][label]["f1"] for label in PUNCT]
    theirs = saved["punctuation"]["per_class_f1"]
    gap = max(abs(a - b) for a, b in zip(ours, theirs, strict=True))
    gap_case = max(
        abs(point["case_per_class"][label]["f1"] - saved["case"]["per_class_f1"][i]) for i, label in enumerate(CASE)
    )
    status = "OK" if max(gap, gap_case) < 1e-6 else "DIFFERS"
    return (f"{name}: max |difference| vs {metrics_path.name}: punctuation {gap:.2e}, case {gap_case:.2e} -> {status} "
            f"(macro non-O {point['all7_macro_f1_non_o']:.4f} vs {saved['punctuation']['macro_f1_non_o']:.4f})")


def fmt(value: float, ci: list[float] | None = None) -> str:
    return f"{value:.3f}" if ci is None else f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def major_key(question_support: int, threshold: int) -> str:
    """Use comma/period/question when there are enough question marks, otherwise comma/period."""
    return "core3_macro_f1" if question_support >= threshold else "comma_period_macro_f1"


def markdown(report: dict) -> str:
    names = report["systems"]
    threshold = report.get("min_question_support", MIN_QUESTION_SUPPORT)
    lines = [f"# PnC evaluation report", "",
             f"Systems: {', '.join(names)}. 95% intervals from {report['bootstrap_iterations']} bootstrap resamples "
             f"of test records (seed {report['seed']}).", ""]
    overall = report["groups"]["overall"]
    labels = {
        "core3_macro_f1": "Major punctuation (comma/period/question) macro-F1",
        "comma_period_macro_f1": "Comma/period macro-F1",
        "comma_f1": "Comma F1", "period_f1": "Period F1", "question_f1": "Question F1",
        "all7_macro_f1_non_o": "All six marks macro-F1 (training metric)",
        "mapped4_macro_f1": "4-label (mapped) macro-F1", "mapped4_micro_f1": "4-label (mapped) micro-F1",
        "case_macro_f1": "Casing macro-F1", "exact_match": "Records fully correct",
    }
    lines += ["## Overall", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for key, label in labels.items():
        lines.append(f"| {label} | " + " | ".join(fmt(overall["systems"][n][key], overall["systems"][n]["ci95"][key]) for n in names) + " |")
    lines += ["", "### All seven labels (F1, test support)", "", "| Label | Support | " + " | ".join(names) + " |",
              "|---|---:|" + "---:|" * len(names)]
    for label in PUNCT:
        support = overall["systems"][names[0]]["all7_per_class"][label]["support"]
        lines.append(f"| {label} | {support:,} | " + " | ".join(fmt(overall["systems"][n]["all7_per_class"][label]["f1"]) for n in names) + " |")
    lines += ["", "### Casing (F1, test support)", "", "| Label | Support | " + " | ".join(names) + " |",
              "|---|---:|" + "---:|" * len(names)]
    for label in CASE:
        support = overall["systems"][names[0]]["case_per_class"][label]["support"]
        lines.append(f"| {label} | {support:,} | " + " | ".join(fmt(overall["systems"][n]["case_per_class"][label]["f1"]) for n in names) + " |")

    if len(names) > 1:
        lines += ["", "## Paired comparisons (later system minus first)", ""]
        for comparison, values in overall["comparisons"].items():
            lines += [f"### {comparison}", "", "| Metric | Difference [95% CI] | P(not better) |", "|---|---:|---:|"]
            for key, label in labels.items():
                v = values[key]
                lines.append(f"| {label} | {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p_not_better']:.3f} |")
            lines.append("")

    lines += ["## By language", "",
              f"Major = comma/period/question macro-F1, or comma/period macro-F1 (marked *) when a language has "
              f"fewer than {threshold} test question marks. Rare marks are not reported per language.", ""]
    per_language_keys = ["major", "comma_f1", "period_f1", "case_macro_f1"]
    short = {"major": "major", "comma_f1": "comma", "period_f1": "period", "case_macro_f1": "case"}
    header = "| Language | Records | Questions | " + " | ".join(f"{n}: {short[k]}" for n in names for k in per_language_keys) + " |"
    lines += [header, "|---|---:|---:|" + "---:|" * (len(names) * len(per_language_keys))]
    for group, values in report["groups"].items():
        if not group.startswith("language:"):
            continue
        language = group.split(":", 1)[1]
        question_support = values["systems"][names[0]]["all7_per_class"]["QUESTION"]["support"]
        chosen = major_key(question_support, threshold)
        marker = "" if chosen == "core3_macro_f1" else "*"
        cells = []
        for n in names:
            for k in per_language_keys:
                key = chosen if k == "major" else k
                cell = fmt(values["systems"][n][key], values["systems"][n]["ci95"][key])
                cells.append(cell + (marker if k == "major" else ""))
        lines.append(f"| {language} | {values['systems'][names[0]]['records']:,} | {question_support} | " + " | ".join(cells) + " |")

    lines += ["", "## By source dataset (point estimates)", "",
              "| Source | Language | Records | Words | " + " | ".join(f"{n}: major / comma / period / case" for n in names) + " |",
              "|---|---|---:|---:|" + "---|" * len(names)]
    for source, values in sorted(report["by_source"].items(), key=lambda item: (next(iter(item[1].values()))["language"], item[0])):
        first = values[names[0]]
        chosen = major_key(first["question_support"], threshold)
        marker = "" if chosen == "core3_macro_f1" else "*"
        cells = [f"{values[n][chosen]:.3f}{marker} / {values[n]['comma_f1']:.3f} / {values[n]['period_f1']:.3f} / {values[n]['case_macro_f1']:.3f}" for n in names]
        lines.append(f"| {source} | {first['language']} | {first['records']:,} | {first['words']:,} | " + " | ".join(cells) + " |")
    lines += ["", f"Values marked * are comma/period macro-F1 (fewer than {threshold} question marks in that source). "
              "Sources with few records give unstable scores; read them as indications only.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None, help="Display names, one per predictions file.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-question-support", type=int, default=MIN_QUESTION_SUPPORT,
                        help="Below this many gold question marks, per-language/per-source 'major' uses comma/period only.")
    parser.add_argument("--check-metrics", type=Path, nargs="*", default=None,
                        help="metrics.json files (same order as --predictions) to confirm the scores reproduce training.")
    args = parser.parse_args()

    names = args.names or [path.parent.name for path in args.predictions]
    if len(names) != len(args.predictions):
        raise ValueError("Give one name per predictions file.")
    systems = {name: SystemCounts(read_jsonl(path)) for name, path in zip(names, args.predictions, strict=True)}

    checks = []
    if args.check_metrics:
        for name, metrics_path in zip(names, args.check_metrics, strict=False):
            checks.append(check_against_metrics(systems[name], metrics_path, name))
            print(checks[-1])

    report = score(systems, args.bootstrap, args.seed)
    report["reproduction_checks"] = checks
    report["min_question_support"] = args.min_question_support
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = markdown(report)
    if checks:
        text += "\n## Reproduction check\n\n" + "\n".join(f"- {line}" for line in checks) + "\n"
    (args.output_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {args.output_dir / 'report.json'} and {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
