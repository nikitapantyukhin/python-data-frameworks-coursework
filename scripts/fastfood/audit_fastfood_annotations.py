"""Проверить и сравнить актуальные JSON-разметки отзывов двух участников."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.fastfood.fastfood_data import normalize_text, token_bigrams
from scripts.geo_reviews.validate_geo_reviews import DEFAULT_DATA_ROOT, parquet_path


ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_ROOT = ROOT / "data" / "annotations" / "fastfood"
DEFAULT_PARTICIPANT_1 = ANNOTATION_ROOT / "fastfood_labeled_participant_1.json"
DEFAULT_PARTICIPANT_2 = ANNOTATION_ROOT / "fastfood_labeled_participant_2.json"
DEFAULT_JSON_REPORT = ROOT / ".local" / "annotation_analysis" / "fastfood_annotation_metrics.json"
DEFAULT_DISAGREEMENTS = ROOT / ".local" / "annotation_analysis" / "fastfood_disagreements.csv"
DEFAULT_MARKDOWN_REPORT = ROOT / "reports" / "fastfood_manual_annotation_quality.md"
DEFAULT_FIGURE = ROOT / "reports" / "figures" / "fastfood_annotation_agreement.png"
ALLOWED_LABELS = ("Отрицательный", "Положительный")
LABEL_TO_INT = {"Отрицательный": 0, "Положительный": 1}


@dataclass(frozen=True)
class Review:
    source_id: str
    text: str
    label: str


@dataclass
class ParsedExport:
    path: Path
    reviews: dict[str, Review]
    summary: dict[str, Any]
    errors: list[str]
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant-1", type=Path, default=DEFAULT_PARTICIPANT_1)
    parser.add_argument("--participant-2", type=Path, default=DEFAULT_PARTICIPANT_2)
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--output-disagreements", type=Path, default=DEFAULT_DISAGREEMENTS)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_MARKDOWN_REPORT)
    parser.add_argument("--output-figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--check-overlap", action="store_true", help="Проверить пересечения с полным Geo Reviews")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.88)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _values(values: Iterable[Any]) -> list[Any]:
    return list(values.tolist() if hasattr(values, "tolist") else values)


def cohens_kappa(left: Iterable[Any], right: Iterable[Any]) -> float | None:
    """Вычислить каппу Коэна для двух последовательностей категорий."""

    left_values = _values(left)
    right_values = _values(right)
    if not left_values or len(left_values) != len(right_values):
        return None
    labels = set(left_values) | set(right_values)
    observed = sum(a == b for a, b in zip(left_values, right_values)) / len(left_values)
    expected = sum(
        left_values.count(label) / len(left_values)
        * right_values.count(label) / len(right_values)
        for label in labels
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1 - expected)


def _annotation_key(item: tuple[int, dict[str, Any]]) -> tuple[str, str, int]:
    position, annotation = item
    return (
        str(annotation.get("updated_at") or annotation.get("created_at") or ""),
        str(annotation.get("created_at") or ""),
        position,
    )


def parse_export(path: Path, expected_count: int = 200) -> ParsedExport:
    path = path.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return ParsedExport(path, {}, {}, [f"cannot read export: {error}"], [])
    if not isinstance(payload, list):
        return ParsedExport(path, {}, {}, ["top-level JSON value must be an array"], [])

    reviews: dict[str, Review] = {}
    texts: list[str] = []
    active_annotations = 0
    cancelled_annotations = 0
    tasks_without_annotation = 0
    tasks_with_multiple = 0
    invalid_label_count = 0

    for task_position, task in enumerate(payload):
        context = f"task[{task_position}]"
        if not isinstance(task, dict) or not isinstance(task.get("data"), dict):
            errors.append(f"{context}: task/data must be objects")
            continue
        data = task["data"]
        source_id = data.get("source_id")
        text_value = data.get("text")
        if not isinstance(source_id, str) or not source_id.strip():
            errors.append(f"{context}: missing source_id")
            continue
        if source_id in reviews:
            errors.append(f"{context}: duplicate source_id {source_id}")
            continue
        if not isinstance(text_value, str) or not text_value.strip():
            errors.append(f"{context} {source_id}: blank or missing text")
            continue
        annotations = task.get("annotations", [])
        if not isinstance(annotations, list):
            errors.append(f"{context} {source_id}: annotations must be an array")
            continue
        cancelled_annotations += sum(
            bool(item.get("was_cancelled")) for item in annotations if isinstance(item, dict)
        )
        active = [
            (position, item)
            for position, item in enumerate(annotations)
            if isinstance(item, dict)
            and not item.get("was_cancelled")
            and isinstance(item.get("result"), list)
            and item["result"]
        ]
        active_annotations += len(active)
        if not active:
            tasks_without_annotation += 1
            errors.append(f"{context} {source_id}: no active non-empty annotation")
            continue
        if len(active) > 1:
            tasks_with_multiple += 1
            warnings.append(f"{context} {source_id}: latest active annotation selected")
        _, annotation = max(active, key=_annotation_key)
        results = annotation["result"]
        if len(results) != 1 or not isinstance(results[0], dict):
            errors.append(f"{context} {source_id}: expected exactly one result")
            continue
        result = results[0]
        value = result.get("value")
        choices = value.get("choices") if isinstance(value, dict) else None
        valid_shape = (
            result.get("type") == "choices"
            and result.get("from_name") == "sentiment"
            and result.get("to_name") == "review"
            and isinstance(choices, list)
            and len(choices) == 1
            and isinstance(choices[0], str)
        )
        if not valid_shape:
            errors.append(f"{context} {source_id}: expected one sentiment choice")
            continue
        label = choices[0]
        if label not in ALLOWED_LABELS:
            invalid_label_count += 1
            errors.append(f"{context} {source_id}: unknown label {label!r}")
            continue
        reviews[source_id] = Review(source_id, text_value, label)
        texts.append(text_value)

    exact_duplicate_extra = len(texts) - len(set(texts))
    normalized = [normalize_text(value) for value in texts]
    normalized_duplicate_extra = len(normalized) - len(set(normalized))
    if exact_duplicate_extra:
        errors.append(f"duplicate review texts: {exact_duplicate_extra} extra rows")
    if normalized_duplicate_extra:
        errors.append(f"normalized duplicate review texts: {normalized_duplicate_extra} extra rows")
    if len(payload) != expected_count:
        errors.append(f"task count {len(payload)} != expected {expected_count}")
    if len(reviews) != expected_count:
        errors.append(f"valid annotation count {len(reviews)} != expected {expected_count}")

    labels = Counter(review.label for review in reviews.values())
    summary = {
        "path": display_path(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "tasks": len(payload),
        "unique_source_ids": len(reviews),
        "active_annotations": active_annotations,
        "selected_annotations": len(reviews),
        "tasks_without_active_annotations": tasks_without_annotation,
        "tasks_with_multiple_active_annotations": tasks_with_multiple,
        "cancelled_annotations": cancelled_annotations,
        "blank_texts": sum(not value.strip() for value in texts),
        "exact_duplicate_texts_extra": exact_duplicate_extra,
        "normalized_duplicate_texts_extra": normalized_duplicate_extra,
        "unknown_labels": invalid_label_count,
        "label_distribution": {label: labels[label] for label in ALLOWED_LABELS},
    }
    return ParsedExport(path, reviews, summary, errors, warnings)


def reviews_frame(parsed: ParsedExport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": review.source_id, "text": review.text, "label": LABEL_TO_INT[review.label]}
            for review in parsed.reviews.values()
        ]
    )


def scan_contact_details(reviews: dict[str, Review]) -> dict[str, list[str]]:
    patterns = {
        "email": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}", re.I),
        "phone": re.compile(
            r"(?<!\d)(?:\+?7|8)[ -]?(?:\(?\d{3}\)?[ -]?)?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)"
        ),
        "url": re.compile(r"(?:https?://|www\.)\S+", re.I),
    }
    return {
        name: [source_id for source_id, review in reviews.items() if pattern.search(review.text)]
        for name, pattern in patterns.items()
    }


def compare_exports(first: ParsedExport, second: ParsedExport) -> dict[str, Any]:
    shared = sorted(set(first.reviews) & set(second.reviews))
    only_first = sorted(set(first.reviews) - set(second.reviews))
    only_second = sorted(set(second.reviews) - set(first.reviews))
    text_mismatches = [
        source_id
        for source_id in shared
        if first.reviews[source_id].text != second.reviews[source_id].text
    ]
    left = [first.reviews[source_id].label for source_id in shared]
    right = [second.reviews[source_id].label for source_id in shared]
    matches = sum(a == b for a, b in zip(left, right))
    disagreements = [
        {
            "source_id": source_id,
            "text": first.reviews[source_id].text,
            "participant_1_label": first.reviews[source_id].label,
            "participant_2_label": second.reviews[source_id].label,
        }
        for source_id in shared
        if first.reviews[source_id].label != second.reviews[source_id].label
    ]
    matrix = {
        row: {
            column: sum(a == row and b == column for a, b in zip(left, right))
            for column in ALLOWED_LABELS
        }
        for row in ALLOWED_LABELS
    }
    total = len(shared)
    return {
        "shared_source_ids": total,
        "only_participant_1": only_first,
        "only_participant_2": only_second,
        "text_mismatch_ids": text_mismatches,
        "matching_labels": matches,
        "differing_labels": total - matches,
        "percentage_agreement": matches / total if total else None,
        "percentage_disagreement": (total - matches) / total if total else None,
        "cohens_kappa": cohens_kappa(left, right),
        "agreement_matrix": matrix,
        "disagreements": disagreements,
    }


def save_figure(first: ParsedExport, second: ParsedExport, comparison: dict[str, Any], path: Path) -> None:
    distributions = pd.DataFrame(
        {
            "Участник 1": first.summary["label_distribution"],
            "Участник 2": second.summary["label_distribution"],
        }
    ).reindex(ALLOWED_LABELS)
    matrix = pd.DataFrame(comparison["agreement_matrix"]).T.reindex(
        index=ALLOWED_LABELS, columns=ALLOWED_LABELS
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    distributions.plot.bar(ax=axes[0], color=["#4C78A8", "#F28E2B"])
    axes[0].set(title="Распределение меток участников", xlabel="", ylabel="Отзывы")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].grid(axis="y", alpha=0.2)
    image = axes[1].imshow(matrix.values, cmap="Blues", vmin=0)
    for row in range(len(ALLOWED_LABELS)):
        for column in range(len(ALLOWED_LABELS)):
            axes[1].text(column, row, str(matrix.iloc[row, column]), ha="center", va="center")
    axes[1].set(
        title="Матрица согласованности",
        xlabel="Участник 2",
        ylabel="Участник 1",
        xticks=range(2),
        yticks=range(2),
        xticklabels=ALLOWED_LABELS,
        yticklabels=ALLOWED_LABELS,
    )
    axes[1].tick_params(axis="x", rotation=20)
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_markdown(summary: dict[str, Any]) -> str:
    first, second = summary["exports"]
    comparison = summary["comparison"]
    matrix = comparison["agreement_matrix"]
    disagreement_rows = "\n".join(
        f"| `{item['source_id']}` | {item['text'].replace('|', '¦')} | "
        f"{item['participant_1_label']} | {item['participant_2_label']} |"
        for item in comparison["disagreements"]
    ) or "| — | Расхождений нет | — | — |"
    return f"""# Контроль качества ручной разметки отзывов

Проверены актуальные JSON-экспорты двух участников для одинаковых 200 отзывов Otzyvru. Сопоставление выполнено по `source_id`; процент совпадений не интерпретируется как точность относительно эталона.

| Показатель | Участник 1 | Участник 2 |
| --- | ---: | ---: |
| Задач | {first['tasks']} | {second['tasks']} |
| Уникальных ID | {first['unique_source_ids']} | {second['unique_source_ids']} |
| Активных аннотаций | {first['active_annotations']} | {second['active_annotations']} |
| Пустых текстов | {first['blank_texts']} | {second['blank_texts']} |
| Лишних дубликатов текстов | {first['exact_duplicate_texts_extra']} | {second['exact_duplicate_texts_extra']} |
| Неизвестных классов | {first['unknown_labels']} | {second['unknown_labels']} |

## Распределение классов

| Класс | Участник 1 | Участник 2 |
| --- | ---: | ---: |
| Отрицательный | {first['label_distribution']['Отрицательный']} | {second['label_distribution']['Отрицательный']} |
| Положительный | {first['label_distribution']['Положительный']} | {second['label_distribution']['Положительный']} |

## Согласованность

| Метрика | Значение |
| --- | ---: |
| Совпадающие метки | {comparison['matching_labels']} |
| Различающиеся метки | {comparison['differing_labels']} |
| Доля совпадений | {comparison['percentage_agreement'] * 100:.2f}% |
| Доля расхождений | {comparison['percentage_disagreement'] * 100:.2f}% |
| Cohen's Kappa | {comparison['cohens_kappa']:.6f} |

Матрица: строки — участник 1, столбцы — участник 2.

| Участник 1 / Участник 2 | Отрицательный | Положительный |
| --- | ---: | ---: |
| Отрицательный | {matrix['Отрицательный']['Отрицательный']} | {matrix['Отрицательный']['Положительный']} |
| Положительный | {matrix['Положительный']['Отрицательный']} | {matrix['Положительный']['Положительный']} |

![Распределения и матрица согласованности](figures/fastfood_annotation_agreement.png)

## Расхождения

| ID | Исходный текст | Участник 1 | Участник 2 |
| --- | --- | --- | --- |
{disagreement_rows}

Единственный спорный текст явно перечисляет как положительные стороны заведения, так и недостатки — очередность посетителей и небольшие столики. Это наблюдение относится к структуре текста, а не объясняет решения участников от их имени. Итоговая согласованная метка не выводится автоматически из двух экспортов.
"""


def main() -> int:
    args = parse_args()
    first = parse_export(args.participant_1, args.expected_count)
    second = parse_export(args.participant_2, args.expected_count)
    comparison = compare_exports(first, second)
    errors = [f"participant_1: {item}" for item in first.errors] + [
        f"participant_2: {item}" for item in second.errors
    ]
    if comparison["only_participant_1"] or comparison["only_participant_2"]:
        errors.append("the exports contain different source_id sets")
    if comparison["text_mismatch_ids"]:
        errors.append("texts differ between exports for shared source_id values")
    warnings = [f"participant_1: {item}" for item in first.warnings] + [
        f"participant_2: {item}" for item in second.warnings
    ]
    contacts = scan_contact_details(first.reviews)
    summary = {
        "status": "PASSED" if not errors else "FAILED",
        "protocol": {
            "expected_reviews": args.expected_count,
            "allowed_labels": list(ALLOWED_LABELS),
            "matching_key": "data.source_id",
            "active_annotation_selection": "latest updated_at, then created_at, then JSON position",
        },
        "exports": [first.summary, second.summary],
        "comparison": comparison,
        "potential_contact_details": contacts,
        "errors": errors,
        "warnings": warnings,
    }

    output_json = args.output_json.expanduser().resolve()
    output_csv = args.output_disagreements.expanduser().resolve()
    output_report = args.output_report.expanduser().resolve()
    output_figure = args.output_figure.expanduser().resolve()
    for path in (output_json, output_csv, output_report, output_figure):
        path.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(comparison["disagreements"]).to_csv(output_csv, index=False)
    output_report.write_text(render_markdown(summary), encoding="utf-8")
    save_figure(first, second, comparison, output_figure)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "tasks": [first.summary.get("tasks"), second.summary.get("tasks")],
                "matching_labels": comparison["matching_labels"],
                "differing_labels": comparison["differing_labels"],
                "cohens_kappa": comparison["cohens_kappa"],
                "errors": errors,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.check_overlap and not errors:
        check_review_overlap(args.participant_1, args.data_root, output_json.parent, args.fuzzy_threshold)
    return int(bool(errors))



def check_review_overlap(annotation_path: Path, data_root: Path, output: Path, fuzzy_threshold: float) -> int:
    export = parse_export(annotation_path)
    if export.errors:
        raise ValueError(f"Актуальная разметка не прошла проверку: {export.errors}")
    manual = reviews_frame(export)
    manual["normalized"] = manual["text"].map(normalize_text)
    exact_lookup: dict[str, list[int]] = defaultdict(list)
    normalized_lookup: dict[str, list[int]] = defaultdict(list)
    bigram_lookup: dict[str, set[int]] = defaultdict(set)
    manual_bigrams: list[set[str]] = []
    for idx, row in manual.iterrows():
        exact_lookup[row["text"]].append(idx)
        normalized_lookup[row["normalized"]].append(idx)
        grams = token_bigrams(row["normalized"])
        manual_bigrams.append(grams)
        for gram in grams:
            bigram_lookup[gram].add(idx)

    source = parquet_path(data_root)
    geo = pd.read_parquet(source, columns=["text"])
    matches: list[dict] = []
    fuzzy_seen: set[tuple[int, int]] = set()
    for geo_idx, text in geo["text"].items():
        exact_ids = exact_lookup.get(text, [])
        normalized = normalize_text(text)
        normalized_ids = normalized_lookup.get(normalized, [])
        for manual_idx in set(exact_ids) | set(normalized_ids):
            matches.append(
                {
                    "manual_id": manual.at[manual_idx, "id"],
                    "geo_row": int(geo_idx),
                    "match_type": "exact" if manual_idx in exact_ids else "normalized",
                    "score": 1.0,
                }
            )
        if len(normalized) < 20 or normalized_ids:
            continue
        grams = token_bigrams(normalized)
        candidate_counts: Counter[int] = Counter()
        for gram in grams:
            # Очень общие биграммы не являются хорошими кандидатными ключами.
            candidate_ids = bigram_lookup.get(gram, set())
            if len(candidate_ids) <= 10:
                candidate_counts.update(candidate_ids)
        for manual_idx, shared in candidate_counts.items():
            pair = (manual_idx, int(geo_idx))
            if pair in fuzzy_seen or shared < 2:
                continue
            target = manual.at[manual_idx, "normalized"]
            length_ratio = min(len(target), len(normalized)) / max(len(target), len(normalized))
            if length_ratio < 0.75:
                continue
            union = grams | manual_bigrams[manual_idx]
            jaccard = len(grams & manual_bigrams[manual_idx]) / len(union) if union else 0
            if jaccard < 0.60:
                continue
            score = SequenceMatcher(None, target, normalized, autojunk=False).ratio()
            if score >= fuzzy_threshold:
                fuzzy_seen.add(pair)
                matches.append(
                    {
                        "manual_id": manual.at[manual_idx, "id"],
                        "geo_row": int(geo_idx),
                        "match_type": "fuzzy_candidate",
                        "score": round(score, 6),
                    }
                )

    result = pd.DataFrame(matches, columns=["manual_id", "geo_row", "match_type", "score"])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "geo_overlap_report.csv", index=False)
    summary = {
        "manual_rows": len(manual),
        "geo_rows": len(geo),
        "match_rows": len(result),
        "unique_manual_ids": int(result["manual_id"].nunique()) if len(result) else 0,
        "counts": result["match_type"].value_counts().to_dict() if len(result) else {},
        "fuzzy_threshold": fuzzy_threshold,
        "note": "fuzzy_candidate требует ручной проверки; строки автоматически не удаляются",
    }
    (output / "geo_overlap_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
