"""Подготовка рабочей тысячи отзывов и чтение разметок."""
from __future__ import annotations

from pathlib import Path
import hashlib, json, re, unicodedata
from typing import Any
import pandas as pd
from scripts.common import ROOT, read, load_catalog
SPACE_RE = re.compile(r'\s+')
NON_WORD_RE = re.compile(r'[^\w]+', flags=re.UNICODE)
DEFAULT_CONFIG = ROOT / "configs" / "fastfood_experiment.json"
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
DEFAULT_SAMPLE = ROOT / "data" / "processed" / "geo_fastfood_brands" / "sample_1000.csv"
DEFAULT_CONSENSUS_ROOT = ROOT / ".local" / "fastfood_annotation"
DEFAULT_SPLIT_OUTPUT = ROOT / "data" / "processed" / "fastfood_experiment"
SPLIT_ORDER = ("train", "validation", "test")
SPLIT_ORDER = ("train", "validation", "test")
def normalize_text(value: object) -> str:
    """Нормализовать текст для дедупликации, не меняя исходное поле."""

    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return SPACE_RE.sub(" ", NON_WORD_RE.sub(" ", text)).strip()


def stable_hash(value: object, seed: int) -> str:
    """Вернуть устойчивый ключ для воспроизводимой сортировки."""

    return hashlib.sha256(f"{seed}\0{value}".encode("utf-8")).hexdigest()


def rubric_set(value: object) -> set[str]:
    """Разобрать строку рубрик на точные непустые компоненты."""

    return {part.strip() for part in str(value).split(";") if part.strip()}


def weak_label_from_rating(value: object) -> int:
    """Преобразовать рейтинг в слабую бинарную метку или ``-1``."""

    if value is None or pd.isna(value):
        return -1
    if value in (1, 2):
        return 0
    if value in (4, 5):
        return 1
    return -1


def token_bigrams(normalized: str) -> set[str]:
    """Получить биграммы слов для поиска близких текстов."""

    tokens = normalized.split()
    return {f"{left}\0{right}" for left, right in zip(tokens, tokens[1:])}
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

def load_data():
    return load_catalog('fastfood')

def original():
    path=ROOT/'data/processed/fastfood_experiment/original.csv'
    frame=pd.read_csv(path) if path.exists() else pd.read_csv(ROOT/'results/fastfood/metadata/original_metadata.csv')
    if 'text' in frame:
        frame['char_len']=frame.text.str.len(); frame['word_len']=frame.text.str.count(r'\S+')
    return frame

def annotation_labels(path):
    rows=[]
    for task in read(path):
        active=[a for a in task['annotations'] if not a.get('was_cancelled')]
        annotation=max(active,key=lambda a:(a.get('updated_at') or '',a.get('created_at') or '',a.get('id',0)))
        choices=[v for r in annotation['result'] for v in r['value'].get('choices',[])]
        rows.append({'source_id':task['data']['source_id'],'text':task['data']['text'],
                     'label':{'Отрицательный':0,'Положительный':1}[choices[0]]})
    return pd.DataFrame(rows)

def reproduce_sample(raw_frame):
    cfg=read(DEFAULT_CONFIG)
    manual=annotation_labels(ROOT/'annotation/fastfood/participant_1.json')
    pool,summary=build_eligible_pool(raw_frame,manual.text)
    sample=sample_by_quotas(pool,cfg['base_sample']['sample_quotas_per_label'],cfg['random_seed'])
    sample['label']=sample['weak_label']
    return assign_brand_splits(sample,cfg['split_quotas_per_brand_and_label'],cfg['random_seed']+1),summary
