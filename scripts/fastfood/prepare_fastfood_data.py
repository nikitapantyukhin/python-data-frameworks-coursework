"""Подготовить Geo-выборку и разбиения Original/Manual: all, sample или splits."""

from __future__ import annotations

import argparse
import hashlib
import sys
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.fastfood.fastfood_data import (
    normalize_text,
    rubric_set,
    stable_hash,
    weak_label_from_rating,
)
from scripts.geo_reviews.validate_geo_reviews import DEFAULT_DATA_ROOT, parquet_path
from scripts.fastfood.audit_fastfood_annotations import (
    DEFAULT_PARTICIPANT_1,
    DEFAULT_PARTICIPANT_2,
    compare_exports,
    parse_export,
    reviews_frame,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "fastfood_experiment.json"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "geo_fastfood_brands"
DEFAULT_ANNOTATIONS = ROOT / "data" / "annotations" / "fastfood"
FASTFOOD_RUBRIC = "Быстрое питание"
BRAND_MATCH_RULE = "normalized_name_whitelist+exact_fastfood_rubric"

BRAND_NAME_WHITELIST: dict[str, tuple[str, ...]] = {
    "KFC": ("KFC", "KFC Авто", "KFC shell Ржавки"),
    "Burger King": ("Бургер Кинг",),
    "Вкусно — и точка": (
        "Вкусно — и точка",
        "Вкусно — и точка. Авто",
        "Вкусно — и точка. Киоск",
    ),
    "Rostic's": ("Rostic's", "Rostic's Авто"),
}


def parse_sample_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalized_brand_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for brand, names in BRAND_NAME_WHITELIST.items():
        for name in names:
            key = normalize_text(name)
            previous = lookup.get(key)
            if previous is not None and previous != brand:
                raise ValueError(f"Название {name!r} сопоставлено нескольким брендам")
            lookup[key] = brand
    return lookup


def match_brand(name: object, rubrics: object) -> tuple[str | None, str | None]:
    """Сопоставить организацию только по whitelist и точной рубрике."""

    if FASTFOOD_RUBRIC not in rubric_set(rubrics):
        return None, None
    brand = normalized_brand_lookup().get(normalize_text(name))
    return (brand, BRAND_MATCH_RULE) if brand is not None else (None, None)


def build_eligible_pool(
    frame: pd.DataFrame,
    manual_texts: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Построить очищенный уникальный пул и агрегаты отбора."""

    required = {"address", "name_ru", "rubrics", "rating", "text"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"В Geo Reviews отсутствуют поля: {sorted(missing)}")

    work = frame.copy()
    work["_source_row"] = work.index.astype(int)
    work["source_id"] = "geo:" + work["_source_row"].astype(str)
    work["normalized_name"] = work["name_ru"].map(normalize_text)
    lookup = normalized_brand_lookup()
    work["brand"] = work["normalized_name"].map(lookup)
    work["has_fastfood_rubric"] = work["rubrics"].map(
        lambda value: FASTFOOD_RUBRIC in rubric_set(value)
    )
    work.loc[~work["has_fastfood_rubric"], "brand"] = pd.NA
    work["brand_match_rule"] = pd.NA
    work.loc[work["brand"].notna(), "brand_match_rule"] = BRAND_MATCH_RULE
    matched = work.loc[work["brand"].notna()].copy()

    matched["weak_label"] = matched["rating"].map(weak_label_from_rating).astype("int8")
    matched["normalized_text"] = matched["text"].map(normalize_text)
    matched["char_len"] = matched["text"].fillna("").astype(str).str.len()
    matched["word_len"] = matched["text"].fillna("").astype(str).str.count(r"\S+")

    usable = matched.loc[
        matched["weak_label"].isin([0, 1]) & matched["normalized_text"].ne("")
    ].copy()
    label_counts = usable.groupby("normalized_text")["weak_label"].nunique()
    brand_counts = usable.groupby("normalized_text")["brand"].nunique()
    label_conflicts = set(label_counts[label_counts.gt(1)].index)
    cross_brand_duplicates = set(brand_counts[brand_counts.gt(1)].index)
    excluded_groups = label_conflicts | cross_brand_duplicates
    without_conflicts = usable.loc[
        ~usable["normalized_text"].isin(excluded_groups)
    ].sort_values("_source_row")
    normalized_duplicate_extra = int(
        without_conflicts.duplicated("normalized_text").sum()
    )
    eligible = without_conflicts.drop_duplicates("normalized_text", keep="first").copy()

    manual_normalized = (
        set(manual_texts.fillna("").astype(str).map(normalize_text))
        if manual_texts is not None
        else set()
    )
    manual_normalized.discard("")
    manual_overlap = eligible["normalized_text"].isin(manual_normalized)
    manual_overlap_rows = int(manual_overlap.sum())
    eligible = eligible.loc[~manual_overlap].copy()

    name_counts = (
        matched.groupby(["brand", "name_ru"], dropna=False)
        .size()
        .sort_index()
    )
    summary: dict[str, Any] = {
        "source_rows": len(frame),
        "brand_match_rule": BRAND_MATCH_RULE,
        "matched_rows": len(matched),
        "matched_name_counts": {
            str(brand): {str(name): int(count) for (_, name), count in group.items()}
            for brand, group in name_counts.groupby(level=0)
        },
        "matched_rating_counts": {
            str(brand): {
                str(int(rating)): int(count)
                for rating, count in part["rating"].value_counts().sort_index().items()
            }
            for brand, part in matched.groupby("brand", sort=False)
        },
        "usable_rows_before_dedup": len(usable),
        "label_conflict_groups": len(label_conflicts),
        "cross_brand_duplicate_groups": len(cross_brand_duplicates),
        "normalized_duplicate_extra": normalized_duplicate_extra,
        "manual_normalized_overlap_rows_removed": manual_overlap_rows,
        "eligible_rows": len(eligible),
        "eligible_class_counts": {
            str(brand): {
                str(int(label)): int(count)
                for label, count in part["weak_label"].value_counts().sort_index().items()
            }
            for brand, part in eligible.groupby("brand", sort=False)
        },
        "eligible_rating_counts": {
            str(brand): {
                str(int(rating)): int(count)
                for rating, count in part["rating"].value_counts().sort_index().items()
            }
            for brand, part in eligible.groupby("brand", sort=False)
        },
    }
    return eligible.reset_index(drop=True), summary


def sample_by_quotas(
    pool: pd.DataFrame,
    quotas_per_label: dict[str, int],
    seed: int,
) -> pd.DataFrame:
    """Детерминированно выполнить заданные бренд-классовые квоты."""

    groups: list[pd.DataFrame] = []
    for brand, quota in quotas_per_label.items():
        for label in (0, 1):
            subset = pool.loc[
                pool["brand"].eq(brand) & pool["weak_label"].eq(label)
            ].copy()
            if len(subset) < quota:
                raise ValueError(
                    f"Недостаточно отзывов {brand}, label={label}: "
                    f"доступно {len(subset)}, требуется {quota}"
                )
            subset["selection_key"] = subset["source_id"].map(
                lambda value: stable_hash(f"{brand}\0{label}\0{value}", seed)
            )
            groups.append(subset.sort_values("selection_key").head(quota))
    sample = pd.concat(groups, ignore_index=True)
    brand_order = {brand: index for index, brand in enumerate(quotas_per_label)}
    sample["_brand_order"] = sample["brand"].map(brand_order)
    return (
        sample.sort_values(["_brand_order", "weak_label", "selection_key"])
        .drop(columns=["_brand_order", "_source_row"], errors="ignore")
        .reset_index(drop=True)
    )


def prepare_sample_main() -> int:
    args = parse_sample_args()
    config = load_config(args.config.resolve())
    seed = int(config["random_seed"])
    quotas = {
        str(brand): int(quota)
        for brand, quota in config["base_sample"]["sample_quotas_per_label"].items()
    }
    source = parquet_path(args.data_root)
    if not source.is_file():
        raise FileNotFoundError(source)
    manual_path = args.annotation_root.resolve() / "fastfood_labeled_participant_1.json"
    if not manual_path.is_file():
        raise FileNotFoundError(manual_path)

    frame = pd.read_parquet(source, columns=["address", "name_ru", "rubrics", "rating", "text"])
    parsed_manual = parse_export(manual_path)
    if parsed_manual.errors:
        raise ValueError(f"Актуальная ручная разметка не прошла проверку: {parsed_manual.errors}")
    manual = reviews_frame(parsed_manual)
    pool, summary = build_eligible_pool(frame, manual["text"])
    sample = sample_by_quotas(pool, quotas, seed)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(output / "available_pool.parquet", index=False)
    sample.to_csv(output / "sample_1000.csv", index=False)
    summary.update(
        {
            "source": str(source),
            "random_seed": seed,
            "sample_rows": len(sample),
            "sample_quotas_per_label": quotas,
            "sample_class_counts": {
                str(int(label)): int(count)
                for label, count in sample["weak_label"].value_counts().sort_index().items()
            },
            "sample_brand_class_counts": {
                str(brand): {
                    str(int(label)): int(count)
                    for label, count in part["weak_label"].value_counts().sort_index().items()
                }
                for brand, part in sample.groupby("brand", sort=False)
            },
        }
    )
    (output / "selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0



DEFAULT_SAMPLE = ROOT / "data" / "processed" / "geo_fastfood_brands" / "sample_1000.csv"
DEFAULT_CONSENSUS_ROOT = ROOT / ".local" / "fastfood_annotation"
DEFAULT_SPLIT_OUTPUT = ROOT / "data" / "processed" / "fastfood_experiment"
SPLIT_ORDER = ("train", "validation", "test")


def parse_split_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotation-root", type=Path, default=DEFAULT_CONSENSUS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SPLIT_OUTPUT)
    return parser.parse_args()


def assign_brand_splits(
    sample: pd.DataFrame,
    quotas: dict[str, dict[str, int]],
    seed: int,
) -> pd.DataFrame:
    """Назначить точные split-квоты отдельно для каждого бренда и класса."""

    result = sample.copy()
    result["split"] = pd.NA
    for brand, split_quotas in quotas.items():
        expected = sum(int(split_quotas[name]) for name in SPLIT_ORDER)
        for label in (0, 1):
            subset = result.loc[
                result["brand"].eq(brand) & result["weak_label"].eq(label)
            ].copy()
            if len(subset) != expected:
                raise ValueError(
                    f"Для {brand}, label={label} найдено {len(subset)}, "
                    f"для разбиения требуется {expected}"
                )
            subset["_split_key"] = subset["source_id"].map(
                lambda value: stable_hash(f"split\0{brand}\0{label}\0{value}", seed)
            )
            ordered = subset.sort_values("_split_key")
            start = 0
            for split in SPLIT_ORDER:
                stop = start + int(split_quotas[split])
                result.loc[ordered.index[start:stop], "split"] = split
                start = stop
    if result["split"].isna().any():
        missing = result.loc[result["split"].isna(), "source_id"].tolist()
        raise ValueError(f"Не назначен split для строк: {missing[:10]}")
    return result


def manual_brand(value: object) -> str:
    mapping = {
        "kfc": "KFC",
        "burger king": "Burger King",
        "mcdonald s": "McDonald's",
        "mcdonalds": "McDonald's",
    }
    key = normalize_text(value)
    if key not in mapping:
        raise ValueError(f"Неизвестный бренд Otzyvru: {value!r}")
    return mapping[key]


def prepare_manual(
    annotation_root: Path,
    participant_1: Path = DEFAULT_PARTICIPANT_1,
    participant_2: Path = DEFAULT_PARTICIPANT_2,
) -> pd.DataFrame:
    """Сверить актуальные JSON с сохранённой ручной адъюдикацией и provenance."""

    final = pd.read_csv(annotation_root / "04_final_dataset.csv")
    provenance = pd.read_csv(annotation_root / "05_provenance.csv")
    required_final = {"id", "text", "label"}
    required_provenance = {
        "id",
        "restaurant",
        "source_site",
        "source_page_url",
        "source_row",
        "source_rating",
        "collection_date",
    }
    if missing := required_final - set(final.columns):
        raise ValueError(f"В 04_final_dataset.csv отсутствуют поля: {sorted(missing)}")
    if missing := required_provenance - set(provenance.columns):
        raise ValueError(f"В 05_provenance.csv отсутствуют поля: {sorted(missing)}")
    merged = final.merge(provenance, on="id", validate="one_to_one")
    if len(merged) != 200 or merged["id"].nunique() != 200:
        raise ValueError("Ожидались 200 уникальных ручных отзывов")
    if not set(merged["label"]).issubset({0, 1}):
        raise ValueError("Ручные метки должны быть равны 0 или 1")

    first = parse_export(participant_1)
    second = parse_export(participant_2)
    if first.errors or second.errors:
        raise ValueError(f"Актуальные JSON не прошли проверку: {first.errors + second.errors}")
    comparison = compare_exports(first, second)
    if comparison["only_participant_1"] or comparison["only_participant_2"]:
        raise ValueError("Наборы source_id в актуальных JSON различаются")
    if comparison["text_mismatch_ids"]:
        raise ValueError("Тексты в актуальных JSON различаются по source_id")

    current = pd.DataFrame(
        [
            {
                "source_id": source_id,
                "current_text": first.reviews[source_id].text,
                "label_participant_1": 1 if first.reviews[source_id].label == "Положительный" else 0,
                "label_participant_2": 1 if second.reviews[source_id].label == "Положительный" else 0,
            }
            for source_id in sorted(first.reviews)
        ]
    )
    merged["source_id"] = "otzyvru:" + merged["id"].astype(str)
    merged = merged.merge(current, on="source_id", validate="one_to_one")
    if len(merged) != 200:
        raise ValueError("Сохранённая адъюдикация не покрывает 200 актуальных source_id")
    if not merged["text"].eq(merged["current_text"]).all():
        raise ValueError("Тексты актуальных JSON отличаются от сохранённой адъюдикации")
    agreements = merged["label_participant_1"].eq(merged["label_participant_2"])
    if not merged.loc[agreements, "label"].eq(
        merged.loc[agreements, "label_participant_1"]
    ).all():
        raise ValueError("Согласованные метки не соответствуют совпавшим актуальным решениям")

    result = pd.DataFrame(
        {
            "source_id": merged["source_id"],
            "address": pd.NA,
            "name_ru": merged["restaurant"],
            "rubrics": pd.NA,
            "rating": merged["source_rating"],
            "text": merged["current_text"],
            "brand": merged["restaurant"].map(manual_brand),
            "brand_match_rule": "otzyvru_provenance.restaurant",
            "weak_label": pd.NA,
            "label": merged["label"].astype("int8"),
            "label_type": "independent_manual_consensus_or_adjudication",
            "source_type": "otzyvru",
            "split": "train",
            "manual_id": merged["id"].astype(str),
            "source_site": merged["source_site"],
            "source_page_url": merged["source_page_url"],
            "source_row": merged["source_row"],
            "collection_date": merged["collection_date"],
        }
    )
    result["normalized_name"] = result["name_ru"].map(normalize_text)
    result["normalized_text"] = result["text"].map(normalize_text)
    result["char_len"] = result["text"].str.len()
    result["word_len"] = result["text"].str.count(r"\S+")
    result["group_id"] = result["normalized_text"].map(
        lambda value: stable_hash(value, 0)
    )
    if result["normalized_text"].eq("").any():
        raise ValueError("В Otzyvru найден пустой нормализованный текст")
    if result["normalized_text"].duplicated().any():
        raise ValueError("В Otzyvru найдены нормализованные дубликаты")
    return result


def frame_digest(frame: pd.DataFrame) -> str:
    """Получить стабильный digest ключевых значений набора."""

    columns = ["source_id", "text", "label", "brand", "normalized_text", "split"]
    ordered = frame[columns].sort_values("source_id")
    payload = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def nested_counts(frame: pd.DataFrame, value: str) -> dict[str, Any]:
    return {
        str(brand): {
            str(int(label)): {
                str(split): int(count)
                for split, count in label_part[value].value_counts().sort_index().items()
            }
            for label, label_part in brand_part.groupby("label", sort=True)
        }
        for brand, brand_part in frame.groupby("brand", sort=False)
    }


def prepare_splits_main() -> int:
    args = parse_split_args()
    config = load_config(args.config.resolve())
    seed = int(config["random_seed"])
    quotas = {
        str(brand): {str(split): int(count) for split, count in values.items()}
        for brand, values in config["split_quotas_per_brand_and_label"].items()
    }
    sample = pd.read_csv(args.sample.resolve())
    required = {"source_id", "text", "rating", "brand", "weak_label", "normalized_text"}
    if missing := required - set(sample.columns):
        raise ValueError(f"В основной выборке отсутствуют поля: {sorted(missing)}")
    if len(sample) != 1000:
        raise ValueError(f"Ожидалось 1000 строк, найдено {len(sample)}")

    original = assign_brand_splits(sample, quotas, seed + 1)
    original["label"] = original["weak_label"].astype("int8")
    original["label_type"] = "weak_rating"
    original["source_type"] = "geo_reviews"
    original["group_id"] = original["normalized_text"].map(
        lambda value: stable_hash(value, 0)
    )
    split_order = {name: index for index, name in enumerate(SPLIT_ORDER)}
    brand_order = {brand: index for index, brand in enumerate(quotas)}
    original["_split_order"] = original["split"].map(split_order)
    original["_brand_order"] = original["brand"].map(brand_order)
    original = (
        original.sort_values(["_split_order", "_brand_order", "label", "source_id"])
        .drop(columns=["_split_order", "_brand_order"])
        .reset_index(drop=True)
    )

    manual_rows = prepare_manual(args.annotation_root.resolve())
    overlap = set(original["normalized_text"]) & set(manual_rows["normalized_text"])
    if overlap:
        raise ValueError(f"Geo Reviews пересекается с Otzyvru: {len(overlap)} текстов")
    combined = pd.concat([original, manual_rows], ignore_index=True, sort=False)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    original.to_csv(output / "original.csv", index=False)
    combined.to_csv(output / "manual.csv", index=False)

    summary = {
        "random_seed": seed,
        "original_rows": len(original),
        "manual_rows": len(combined),
        "manual_rows_added": len(manual_rows),
        "original_split_counts": {
            str(split): int(count)
            for split, count in original["split"].value_counts().items()
        },
        "manual_split_counts": {
            str(split): int(count)
            for split, count in combined["split"].value_counts().items()
        },
        "original_split_class_counts": {
            str(split): {
                str(int(label)): int(count)
                for label, count in part["label"].value_counts().sort_index().items()
            }
            for split, part in original.groupby("split", sort=False)
        },
        "original_brand_label_split_counts": nested_counts(original, "split"),
        "manual_brand_counts": {
            str(brand): int(count)
            for brand, count in manual_rows["brand"].value_counts().items()
        },
        "manual_class_counts": {
            str(int(label)): int(count)
            for label, count in manual_rows["label"].value_counts().sort_index().items()
        },
        "geo_manual_normalized_overlap": len(overlap),
        "validation_digest_original": frame_digest(
            original.loc[original["split"].eq("validation")]
        ),
        "validation_digest_manual": frame_digest(
            combined.loc[combined["split"].eq("validation")]
        ),
        "test_digest_original": frame_digest(original.loc[original["split"].eq("test")]),
        "test_digest_manual": frame_digest(combined.loc[combined["split"].eq("test")]),
    }
    if summary["validation_digest_original"] != summary["validation_digest_manual"]:
        raise ValueError("Validation различается между Original и Manual")
    if summary["test_digest_original"] != summary["test_digest_manual"]:
        raise ValueError("Test различается между Original и Manual")
    (output / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0



def main() -> int:
    action = sys.argv[1] if len(sys.argv) > 1 else "all"
    if action in ("-h", "--help"):
        print("python -m scripts.fastfood.prepare_fastfood_data [all|sample|splits] [параметры этапа]")
        print("all: оба этапа с настройками по умолчанию; sample/splits --help: параметры этапа.")
        return 0
    if action not in ("all", "sample", "splits"):
        raise SystemExit("Ожидалось all, sample или splits")
    if len(sys.argv) > 1:
        del sys.argv[1]
    if action == "all" and len(sys.argv) > 1:
        raise SystemExit("Для нестандартных путей запускайте sample и splits отдельно")
    if action in ("all", "sample"):
        status = prepare_sample_main()
        if status:
            return status
    return prepare_splits_main() if action in ("all", "splits") else 0

if __name__ == "__main__":
    raise SystemExit(main())
