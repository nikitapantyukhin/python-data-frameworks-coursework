"""Синонимическое обогащение и проверка сохранённых LLM-перефразирований."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import hashlib, itertools, json, random, re, time
import pandas as pd
from scripts.fastfood.prepare import normalize_text, stable_hash, token_bigrams
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/fastfood_experiment"
OUTPUT = ROOT / "data/synthetic/fastfood"
CONFIG = ROOT / "configs/fastfood_experiment.json"
LEXICON = ROOT / "configs/fastfood_synonyms.json"
METHODS = ("synonym_replacement", "llm_paraphrasing")
FIELDS = {"source_id", "parent_source_id", "text", "label", "augmentation_method",
          "is_synthetic", "group_id", "source_type", "split"}
PROMPT = (
    "Перефразируй каждый русский пользовательский отзыв естественным языком. "
    "Сохрани смысл, тональность, существенные детали, отрицания, числа, названия "
    "и факты; ничего не придумывай. Не исправляй слабую метку по рейтингу. "
    "Меняй формулировки и структуру, избегай шаблонов и дословного копирования. "
    "Верни JSONL с parent_source_id и text. Источники — исключительно Original train."
)
def dedup_key(text):
    """Усилить общую нормализацию: буквальные переносы и е/ё эквивалентны."""
    return normalize_text(text.replace("\\n", " ").replace("\\r", " ")).replace("ё", "е")


@lru_cache(maxsize=8192)
def text_features(text):
    norm = dedup_key(text)
    return norm, frozenset(token_bigrams(norm))


def read_jsonl(path):
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"В {path} каждая строка должна быть JSON-объектом")
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def load_inputs(data=DATA):
    original = pd.read_csv(data / "original.csv", keep_default_na=False)
    combined = pd.read_csv(data / "manual.csv", keep_default_na=False)
    manual = combined.loc[combined.source_type.eq("otzyvru")].copy()
    for frame in (original, manual):
        if frame.source_id.duplicated().any() or frame.text.map(normalize_text).eq("").any():
            raise ValueError("Повреждён исходный набор")
    if not original.source_type.eq("geo_reviews").all():
        raise ValueError("Original должен содержать только Geo Reviews")
    return original, manual


def targets(original):
    # Округление вверх обеспечивает >=100% даже для нечётного размера.
    per_method = (len(original) + 1) // 2
    train = original.loc[original.split.eq("train")]
    counts = train.label.value_counts().sort_index()
    if set(counts.index) != {0, 1}:
        raise ValueError("Нужны оба класса в train")
    negative = round(per_method * int(counts[0]) / len(train))
    return {0: negative, 1: per_method - negative}


def make_record(parent, text, method):
    digest = hashlib.sha256((method + "\0" + parent["source_id"] + "\0" + text).encode()).hexdigest()[:24]
    return {
        "source_id": f"synthetic:{digest}", "parent_source_id": parent["source_id"],
        "text": text, "label": int(parent["label"]), "augmentation_method": method,
        "is_synthetic": True, "group_id": parent["group_id"],
        "source_type": "synthetic", "split": "train",
    }


def near_matches(text, holdout, threshold=0.88):
    """Биграммный Jaccard ИЛИ символьный SequenceMatcher; только holdout.

    Порог — сигнал для исключения кандидата, не семантическая оценка.
    Близость к собственному train-родителю здесь не проверяется.
    """
    norm, bigrams = text_features(text)
    found = []
    for row in holdout:
        other, other_bigrams = text_features(row["text"])
        union = bigrams | other_bigrams
        jaccard = len(bigrams & other_bigrams) / len(union) if union else 0
        ratio = 0.0
        if min(len(norm), len(other)) / max(len(norm), len(other), 1) >= threshold / (2 - threshold):
            matcher = SequenceMatcher(None, norm, other, autojunk=False)
            if matcher.quick_ratio() >= threshold:
                ratio = matcher.ratio()
        if max(jaccard, ratio) >= threshold:
            found.append({"source_id": row["source_id"], "split": row["split"],
                          "jaccard": jaccard, "character_ratio": ratio})
    return found


def protected_tokens(text):
    # Маркеры сохраняются буквально. Это консервативный фильтр, не доказательство смысла.
    text = text.replace("\\n", " ").replace("\\r", " ")
    tokens = re.findall(r"\b(?:не|ни|нет|без|никогда|ничего|никто|нигде|нельзя)\b|\d+(?:[.,:]\d+)*", text.casefold())
    return Counter(tokens)


def validate(rows, original, manual, require_target=False):
    train = {r["source_id"]: r for r in original.loc[original.split.eq("train")].to_dict("records")}
    forbidden = {dedup_key(t) for t in itertools.chain(original.text, manual.text)}
    holdout = original.loc[~original.split.eq("train")].to_dict("records")
    seen_ids, seen_texts = set(), set()
    errors = []
    for i, row in enumerate(rows):
        issues = []
        if missing := FIELDS - row.keys():
            errors.append({"row": i, "reasons": [f"missing_fields:{sorted(missing)}"]})
            continue
        text = row["text"]
        norm = dedup_key(text) if isinstance(text, str) else ""
        parent_id = row["parent_source_id"]
        parent = train.get(parent_id) if isinstance(parent_id, str) else None
        if not norm:
            issues.append("empty_text")
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            issues.append("invalid_label")
        valid_id = isinstance(row["source_id"], str) and row["source_id"].startswith("synthetic:")
        if not valid_id:
            issues.append("invalid_id")
        if valid_id and row["source_id"] in seen_ids:
            issues.append("duplicate_id")
        if norm in seen_texts or norm in forbidden:
            issues.append("normalized_duplicate")
        if valid_id:
            seen_ids.add(row["source_id"])
        seen_texts.add(norm)
        if row["augmentation_method"] not in METHODS:
            issues.append("invalid_method")
        if row["is_synthetic"] is not True or row["source_type"] != "synthetic" or row["split"] != "train":
            issues.append("invalid_provenance")
        if parent is None:
            issues.append("parent_not_in_original_train")
        else:
            if row["label"] != parent["label"]:
                issues.append("label_mismatch")
            if row["group_id"] != parent["group_id"]:
                issues.append("group_mismatch")
            if isinstance(text, str) and protected_tokens(text) != protected_tokens(parent["text"]):
                issues.append("negation_or_number_changed")
            if isinstance(text, str) and row["augmentation_method"] in METHODS and row["source_id"] != make_record(parent, text, row["augmentation_method"])["source_id"]:
                issues.append("id_content_mismatch")
        if norm and near_matches(text, holdout):
            issues.append("near_holdout")
        if issues:
            errors.append({"row": i, "source_id": row["source_id"], "reasons": issues})
    if require_target:
        quotas = targets(original)
        counts = Counter((r.get("augmentation_method"), r.get("label")) for r in rows)
        for method in METHODS:
            for label, count in quotas.items():
                if counts[method, label] != count:
                    errors.append({"reasons": [f"target:{method}:{label}:{counts[method,label]}!={count}"]})
    return errors


def synonym_candidates(text, lexicon, rng):
    matches = []
    for phrase, alternatives in lexicon.items():
        for match in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.IGNORECASE):
            # Не менять имена/вывески в кавычках, прописные сокращения и отрицания рядом.
            token = match.group()
            prefix = text[max(0, match.start() - 30):match.start()]
            if token.isupper() or re.search(r"(?:не|ни|без)\s*$", prefix, re.I):
                continue
            if text[:match.start()].count('"') % 2 or text[:match.start()].count('«') > text[:match.start()].count('»'):
                continue
            # «около ресторана» не равно «примерно ресторана».
            if phrase == "около" and not re.match(r"\s*\d", text[match.end():]):
                continue
            if phrase == "очень" and not re.match(r"\s+[а-яё]+", text[match.end():], re.I):
                continue
            for replacement in alternatives:
                if token[0].isupper():
                    replacement = replacement[0].upper() + replacement[1:]
                matches.append((match.start(), match.end(), replacement))
    rng.shuffle(matches)
    # Один-два локальных изменения; родитель используется не чаще одного раза за проход.
    for size in (1, 2):
        for changes in itertools.combinations(matches, size):
            changes = sorted(changes)
            if any(a[1] > b[0] for a, b in zip(changes, changes[1:])):
                continue
            result = text
            for start, end, replacement in reversed(changes):
                result = result[:start] + replacement + result[end:]
            yield result


def generate_synonyms(original, manual, lexicon, seed, existing=()):
    started = time.perf_counter()
    rng = random.Random(seed)
    quotas = targets(original)
    parents = original.loc[original.split.eq("train")].to_dict("records")
    parents.sort(key=lambda p: stable_hash(p["source_id"], seed))
    iterators = {p["source_id"]: iter(synonym_candidates(p["text"], lexicon, rng)) for p in parents}
    rows, rejected = [], []
    counts = Counter()
    seen = {dedup_key(r["text"]) for r in existing}
    seen.update(dedup_key(t) for t in itertools.chain(original.text, manual.text))
    holdout = original.loc[~original.split.eq("train")].to_dict("records")
    while any(counts[label] < count for label, count in quotas.items()):
        progress = False
        for parent in parents:
            label = int(parent["label"])
            if counts[label] >= quotas[label]:
                continue
            for candidate in iterators[parent["source_id"]]:
                norm = dedup_key(candidate)
                reason = "normalized_duplicate" if norm in seen else None
                if reason is None and near_matches(candidate, holdout):
                    reason = "near_holdout"
                if reason:
                    rejected.append({"parent_source_id": parent["source_id"], "reason": reason,
                                     "text_sha256": hashlib.sha256(candidate.encode()).hexdigest()})
                    continue
                rows.append(make_record(parent, candidate, METHODS[0]))
                counts[label] += 1
                seen.add(norm)
                progress = True
                break
        if not progress:
            break
    return rows, {"seconds": time.perf_counter() - started, "rejected": rejected,
                  "seed": seed, "target": quotas}


def all_rows(output):
    rows = []
    for method in METHODS:
        part = read_jsonl(output / f"{method}.jsonl")
        if any(r.get("augmentation_method") != method for r in part):
            raise ValueError(f"Метод записи отличается от имени файла {method}")
        rows.extend(part)
    return rows

def saved_examples():
    return json.loads((ROOT/'results/fastfood/synthetic_quality/text_examples.json').read_text())
