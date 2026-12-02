"""Проверить и сравнить два JSON-экспорта Label Studio для 200 изображений."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_ROOT = ROOT / "data" / "processed" / "hagrid_manual_enrichment" / "images"
ANNOTATION_ROOT = ROOT / "data" / "annotations" / "hagrid"
DEFAULT_PARTICIPANT_1 = ANNOTATION_ROOT / "hagrid_labeled_participant_1.json"
DEFAULT_PARTICIPANT_2 = ANNOTATION_ROOT / "hagrid_labeled_participant_2.json"
DEFAULT_JSON_REPORT = (
    ROOT / ".local" / "annotation_analysis" / "hagrid_annotation_metrics.json"
)
DEFAULT_LOWEST_IOU = ROOT / ".local" / "annotation_analysis" / "hagrid_lowest_iou.csv"
DEFAULT_MARKDOWN_REPORT = ROOT / "reports" / "hagrid_manual_annotation_quality.md"
DEFAULT_CLASS_FIGURE = ROOT / "reports" / "figures" / "hagrid_annotation_class_agreement.png"
DEFAULT_IOU_FIGURE = ROOT / "reports" / "figures" / "hagrid_annotation_iou.png"
DEFAULT_EXAMPLES_FIGURE = ROOT / "reports" / "figures" / "hagrid_bbox_comparison_examples.png"
ALLOWED_LABELS = ("like", "dislike", "palm", "fist")


@dataclass(frozen=True)
class Box:
    label: str
    x: float
    y: float
    width: float
    height: float
    original_width: int
    original_height: int
    rotation: float
    image_rotation: float

    @property
    def signature(self) -> tuple[Any, ...]:
        return (
            self.label,
            self.x,
            self.y,
            self.width,
            self.height,
            self.original_width,
            self.original_height,
            self.rotation,
            self.image_rotation,
        )


@dataclass
class SelectedTask:
    source_id: str
    image_url: str
    task_id: Any
    project: Any
    annotation_id: Any
    completed_by: Any
    annotation_created_at: Any
    annotation_updated_at: Any
    boxes: list[Box]
    active_annotations: int
    result_signature: str


@dataclass
class ParsedExport:
    path: Path
    tasks: dict[str, SelectedTask]
    summary: dict[str, Any]
    errors: list[str]
    warnings: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant-1", type=Path, default=DEFAULT_PARTICIPANT_1)
    parser.add_argument("--participant-2", type=Path, default=DEFAULT_PARTICIPANT_2)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--output-lowest-iou", type=Path, default=DEFAULT_LOWEST_IOU)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_MARKDOWN_REPORT)
    parser.add_argument("--output-class-figure", type=Path, default=DEFAULT_CLASS_FIGURE)
    parser.add_argument("--output-iou-figure", type=Path, default=DEFAULT_IOU_FIGURE)
    parser.add_argument("--output-examples-figure", type=Path, default=DEFAULT_EXAMPLES_FIGURE)
    parser.add_argument("--expected-tasks", type=int, default=200)
    parser.add_argument("--expected-per-class", type=int, default=50)
    parser.add_argument(
        "--bbox-tolerance-percent",
        type=float,
        default=1e-4,
        help="Допуск для округления координат Label Studio в процентах.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_result_signature(results: Any) -> str:
    """Сигнатура содержательной части result без служебных полей Label Studio."""

    if not isinstance(results, list):
        return "<invalid>"
    normalized = []
    for result in results:
        if not isinstance(result, dict):
            normalized.append(result)
            continue
        normalized.append(
            {
                "original_width": result.get("original_width"),
                "original_height": result.get("original_height"),
                "image_rotation": result.get("image_rotation", 0),
                "from_name": result.get("from_name"),
                "to_name": result.get("to_name"),
                "type": result.get("type"),
                "value": result.get("value"),
            }
        )
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def annotation_sort_key(annotation: dict[str, Any], position: int) -> tuple[str, str, int]:
    return (
        str(annotation.get("updated_at") or annotation.get("created_at") or ""),
        str(annotation.get("created_at") or ""),
        position,
    )


def image_name_from_url(image_url: str) -> str | None:
    parsed = urlsplit(image_url)
    values = parse_qs(parsed.query).get("d", [])
    if len(values) != 1:
        return None
    relative = Path(values[0])
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
        return None
    if relative.parts[0] != "images":
        return None
    return relative.name


def parse_box(
    result: Any,
    context: str,
    errors: list[str],
    warnings: list[str],
    tolerance: float,
) -> tuple[Box | None, bool]:
    if not isinstance(result, dict):
        errors.append(f"{context}: result is not an object")
        return None, False
    if result.get("type") != "rectanglelabels":
        errors.append(f"{context}: unsupported result type {result.get('type')!r}")
        return None, False
    value = result.get("value")
    if not isinstance(value, dict):
        errors.append(f"{context}: value is not an object")
        return None, False
    labels = value.get("rectanglelabels")
    if not isinstance(labels, list) or len(labels) != 1 or labels[0] not in ALLOWED_LABELS:
        errors.append(f"{context}: expected exactly one of {ALLOWED_LABELS}, got {labels!r}")
        return None, False
    numeric_fields = {
        "x": value.get("x"),
        "y": value.get("y"),
        "width": value.get("width"),
        "height": value.get("height"),
        "rotation": value.get("rotation", 0),
        "image_rotation": result.get("image_rotation", 0),
        "original_width": result.get("original_width"),
        "original_height": result.get("original_height"),
    }
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in numeric_fields.values()):
        errors.append(f"{context}: bbox contains missing or non-numeric fields")
        return None, False
    if any(not math.isfinite(float(item)) for item in numeric_fields.values()):
        errors.append(f"{context}: bbox contains a non-finite number")
        return None, False
    box = Box(label=labels[0], **{key: numeric_fields[key] for key in numeric_fields})
    if box.original_width <= 0 or box.original_height <= 0:
        errors.append(f"{context}: original image dimensions must be positive")
        return None, False
    if box.width <= 0 or box.height <= 0:
        errors.append(f"{context}: bbox dimensions must be positive")
        return None, False
    if box.rotation != 0 or box.image_rotation != 0:
        errors.append(f"{context}: rotated bbox is outside the current comparison protocol")
        return None, False
    edges = (box.x, box.y, box.x + box.width, box.y + box.height)
    if min(edges[:2]) < -tolerance or max(edges[2:]) > 100 + tolerance:
        errors.append(f"{context}: bbox exceeds [0, 100] beyond tolerance: {edges}")
        return None, False
    tolerated = min(edges[:2]) < 0 or max(edges[2:]) > 100
    if tolerated:
        warnings.append(f"{context}: bbox touches boundary within rounding tolerance: {edges}")
    return box, tolerated


def parse_export(
    path: Path,
    image_root: Path,
    expected_tasks: int,
    expected_per_class: int,
    tolerance: float,
    image_size_cache: dict[str, tuple[int, int]],
) -> ParsedExport:
    path = path.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return ParsedExport(path, {}, {}, [f"cannot read export: {error}"], [])
    if not isinstance(payload, list):
        return ParsedExport(path, {}, {}, ["top-level JSON value must be an array"], [])

    selected: dict[str, SelectedTask] = {}
    seen_images: Counter[str] = Counter()
    task_ids: Counter[str] = Counter()
    active_annotations_total = 0
    cancelled_annotations = 0
    empty_annotations = 0
    tasks_without_active = 0
    tasks_with_multiple = 0
    repeated_identical_submissions = 0
    repeated_divergent_variants = 0
    duplicate_boxes = 0
    tolerated_boxes = 0
    prediction_comparisons = 0
    changed_from_prediction = 0
    missing_images = 0
    dimension_mismatches = 0

    for task_position, task in enumerate(payload):
        context = f"task[{task_position}]"
        if not isinstance(task, dict):
            errors.append(f"{context}: task is not an object")
            continue
        data = task.get("data")
        if not isinstance(data, dict):
            errors.append(f"{context}: data is not an object")
            continue
        source_id = data.get("source_id")
        image_url = data.get("image")
        if not isinstance(source_id, str) or not source_id:
            errors.append(f"{context}: missing source_id")
            continue
        if not isinstance(image_url, str) or not image_url:
            errors.append(f"{context}: missing image URL")
            continue
        if source_id in selected:
            errors.append(f"{context}: duplicate source_id {source_id}")
            continue
        seen_images[image_url] += 1
        if task.get("id") is not None:
            task_ids[str(task["id"])] += 1

        annotations = task.get("annotations", [])
        if not isinstance(annotations, list):
            errors.append(f"{context}: annotations is not an array")
            continue
        cancelled_annotations += sum(
            1 for annotation in annotations if isinstance(annotation, dict) and annotation.get("was_cancelled")
        )
        empty_annotations += sum(
            1
            for annotation in annotations
            if isinstance(annotation, dict) and not annotation.get("was_cancelled") and not annotation.get("result")
        )
        active = [
            (position, annotation)
            for position, annotation in enumerate(annotations)
            if isinstance(annotation, dict)
            and not annotation.get("was_cancelled")
            and isinstance(annotation.get("result"), list)
            and annotation["result"]
        ]
        active_annotations_total += len(active)
        if not active:
            tasks_without_active += 1
            errors.append(f"{context} {source_id}: no active non-empty annotation")
            continue
        if len(active) > 1:
            tasks_with_multiple += 1
            signatures = {canonical_result_signature(annotation["result"]) for _, annotation in active}
            repeated_identical_submissions += len(active) - len(signatures)
            repeated_divergent_variants += len(signatures) - 1
            if len(signatures) > 1:
                warnings.append(
                    f"{context} {source_id}: multiple active annotations differ; latest timestamp/order selected"
                )
        selected_position, annotation = max(
            active, key=lambda item: annotation_sort_key(item[1], item[0])
        )
        del selected_position

        boxes: list[Box] = []
        for result_position, result in enumerate(annotation["result"]):
            box, tolerated = parse_box(
                result,
                f"{context} {source_id} result[{result_position}]",
                errors,
                warnings,
                tolerance,
            )
            if box is not None:
                boxes.append(box)
                tolerated_boxes += int(tolerated)
        box_counts = Counter(box.signature for box in boxes)
        duplicate_boxes += sum(count - 1 for count in box_counts.values() if count > 1)

        prediction = annotation.get("prediction")
        if isinstance(prediction, dict) and isinstance(prediction.get("result"), list):
            prediction_comparisons += 1
            if canonical_result_signature(annotation["result"]) != canonical_result_signature(
                prediction["result"]
            ):
                changed_from_prediction += 1

        image_name = image_name_from_url(image_url)
        if image_name is None:
            errors.append(f"{context} {source_id}: unsupported local image URL {image_url!r}")
        else:
            image_path = image_root / image_name
            if image_name not in image_size_cache:
                try:
                    with Image.open(image_path) as image:
                        image_size_cache[image_name] = ImageOps.exif_transpose(image).size
                except (OSError, ValueError) as error:
                    errors.append(f"{context} {source_id}: cannot open {image_name}: {error}")
                    missing_images += 1
            actual_size = image_size_cache.get(image_name)
            if actual_size is not None:
                for box in boxes:
                    if (box.original_width, box.original_height) != actual_size:
                        dimension_mismatches += 1
                        errors.append(
                            f"{context} {source_id}: bbox dimensions "
                            f"{(box.original_width, box.original_height)} != image {actual_size}"
                        )

        selected[source_id] = SelectedTask(
            source_id=source_id,
            image_url=image_url,
            task_id=task.get("id"),
            project=task.get("project"),
            annotation_id=annotation.get("id"),
            completed_by=annotation.get("completed_by"),
            annotation_created_at=annotation.get("created_at"),
            annotation_updated_at=annotation.get("updated_at"),
            boxes=boxes,
            active_annotations=len(active),
            result_signature=canonical_result_signature(annotation["result"]),
        )

    duplicate_image_tasks = sum(count - 1 for count in seen_images.values() if count > 1)
    duplicate_task_ids = sum(count - 1 for count in task_ids.values() if count > 1)
    if len(payload) != expected_tasks:
        errors.append(f"task count {len(payload)} != expected {expected_tasks}")
    if duplicate_image_tasks:
        errors.append(f"duplicate image tasks: {duplicate_image_tasks}")
    if duplicate_task_ids:
        errors.append(f"duplicate task IDs: {duplicate_task_ids}")

    labels = Counter(box.label for task in selected.values() for box in task.boxes)
    selected_box_count = sum(labels.values())
    one_box_per_task = all(len(task.boxes) == 1 for task in selected.values())
    strict_class_quota = expected_tasks == expected_per_class * len(ALLOWED_LABELS)
    if one_box_per_task and len(selected) == expected_tasks and strict_class_quota:
        expected_distribution = {label: expected_per_class for label in ALLOWED_LABELS}
        if {label: labels[label] for label in ALLOWED_LABELS} != expected_distribution:
            errors.append(f"class distribution differs: {dict(labels)}")
    elif selected and not one_box_per_task:
        warnings.append("not every selected task has exactly one bbox; per-image class balance is not inferred")

    summary = {
        "path": display_path(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "tasks": len(payload),
        "unique_source_ids": len(selected),
        "unique_images": len(seen_images),
        "active_annotations": active_annotations_total,
        "selected_annotations": len(selected),
        "tasks_without_active_annotations": tasks_without_active,
        "cancelled_annotations": cancelled_annotations,
        "empty_active_annotations": empty_annotations,
        "tasks_with_multiple_active_annotations": tasks_with_multiple,
        "repeated_identical_submissions": repeated_identical_submissions,
        "repeated_divergent_variants": repeated_divergent_variants,
        "duplicate_image_tasks": duplicate_image_tasks,
        "duplicate_task_ids": duplicate_task_ids,
        "duplicate_boxes_in_selected_annotations": duplicate_boxes,
        "selected_boxes": selected_box_count,
        "class_distribution": {label: labels[label] for label in ALLOWED_LABELS},
        "tolerated_boundary_roundings": tolerated_boxes,
        "missing_or_unreadable_images": missing_images,
        "image_dimension_mismatches": dimension_mismatches,
        "prediction_comparisons": prediction_comparisons,
        "tasks_changed_from_imported_prediction": changed_from_prediction,
        "project_values": sorted({str(task.project) for task in selected.values()}),
        "completed_by_values": sorted({str(task.completed_by) for task in selected.values()}),
    }
    return ParsedExport(path, selected, summary, errors, warnings)


def bbox_iou(left: Box, right: Box) -> float:
    if left.signature == right.signature:
        return 1.0
    intersection_width = max(0.0, min(left.x + left.width, right.x + right.width) - max(left.x, right.x))
    intersection_height = max(
        0.0, min(left.y + left.height, right.y + right.height) - max(left.y, right.y)
    )
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    if union <= 0:
        return 0.0
    return min(1.0, max(0.0, intersection / union))


def best_box_matching(left: list[Box], right: list[Box]) -> tuple[list[tuple[int, int, float]], int, int]:
    """Максимизировать сумму IoU внутри одного класса без сторонних зависимостей."""

    swapped = False
    small, large = left, right
    if len(small) > len(large):
        small, large = large, small
        swapped = True

    @lru_cache(maxsize=None)
    def solve(index: int, used_mask: int) -> tuple[float, tuple[tuple[int, int], ...]]:
        if index == len(small):
            return 0.0, ()
        best_score = -1.0
        best_pairs: tuple[tuple[int, int], ...] = ()
        for large_index in range(len(large)):
            if used_mask & (1 << large_index):
                continue
            score, pairs = solve(index + 1, used_mask | (1 << large_index))
            score += bbox_iou(small[index], large[large_index])
            candidate = ((index, large_index),) + pairs
            if score > best_score or (math.isclose(score, best_score) and candidate < best_pairs):
                best_score = score
                best_pairs = candidate
        return best_score, best_pairs

    if not small:
        return [], len(left), len(right)
    _, index_pairs = solve(0, 0)
    pairs: list[tuple[int, int, float]] = []
    for small_index, large_index in index_pairs:
        left_index, right_index = (
            (large_index, small_index) if swapped else (small_index, large_index)
        )
        pairs.append((left_index, right_index, bbox_iou(left[left_index], right[right_index])))
    return pairs, len(left) - len(pairs), len(right) - len(pairs)


def cohens_kappa(left: list[str], right: list[str]) -> float | None:
    if not left or len(left) != len(right):
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        left_counts[label] / len(left) * right_counts[label] / len(right)
        for label in set(left_counts) | set(right_counts)
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1 - expected)


def compare_exports(left: ParsedExport, right: ParsedExport) -> dict[str, Any]:
    shared = sorted(set(left.tasks) & set(right.tasks))
    only_left = sorted(set(left.tasks) - set(right.tasks))
    only_right = sorted(set(right.tasks) - set(left.tasks))
    class_multiset_agreement = 0
    single_left: list[str] = []
    single_right: list[str] = []
    ious: list[float] = []
    per_class_ious: dict[str, list[float]] = {label: [] for label in ALLOWED_LABELS}
    exact_box_matches = 0
    unmatched_left = 0
    unmatched_right = 0
    differing_tasks: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    metadata_overlap = Counter()

    for source_id in shared:
        left_task = left.tasks[source_id]
        right_task = right.tasks[source_id]
        if left_task.task_id is not None and left_task.task_id == right_task.task_id:
            metadata_overlap["same_task_id"] += 1
        if left_task.annotation_id is not None and left_task.annotation_id == right_task.annotation_id:
            metadata_overlap["same_annotation_id"] += 1
        if left_task.completed_by is not None and left_task.completed_by == right_task.completed_by:
            metadata_overlap["same_completed_by"] += 1
        if left_task.project is not None and left_task.project == right_task.project:
            metadata_overlap["same_project"] += 1
        if (
            left_task.annotation_created_at is not None
            and left_task.annotation_created_at == right_task.annotation_created_at
        ):
            metadata_overlap["same_annotation_created_at"] += 1
        if (
            left_task.annotation_updated_at is not None
            and left_task.annotation_updated_at == right_task.annotation_updated_at
        ):
            metadata_overlap["same_annotation_updated_at"] += 1

        left_classes = sorted(box.label for box in left_task.boxes)
        right_classes = sorted(box.label for box in right_task.boxes)
        class_equal = left_classes == right_classes
        class_multiset_agreement += int(class_equal)
        if len(left_task.boxes) == len(right_task.boxes) == 1:
            single_left.append(left_task.boxes[0].label)
            single_right.append(right_task.boxes[0].label)

        task_ious: list[float] = []
        task_exact = 0
        task_unmatched_left = 0
        task_unmatched_right = 0
        for label in ALLOWED_LABELS:
            left_boxes = [box for box in left_task.boxes if box.label == label]
            right_boxes = [box for box in right_task.boxes if box.label == label]
            pairs, missing_left, missing_right = best_box_matching(left_boxes, right_boxes)
            values = [value for _, _, value in pairs]
            task_ious.extend(values)
            ious.extend(values)
            per_class_ious[label].extend(values)
            pair_exact = sum(
                left_boxes[left_index].signature == right_boxes[right_index].signature
                for left_index, right_index, _ in pairs
            )
            task_exact += pair_exact
            exact_box_matches += pair_exact
            task_unmatched_left += missing_left
            task_unmatched_right += missing_right
        unmatched_left += task_unmatched_left
        unmatched_right += task_unmatched_right
        task_rows.append(
            {
                "source_id": source_id,
                "image": left_task.image_url,
                "participant_1_classes": left_classes,
                "participant_2_classes": right_classes,
                "iou_min": min(task_ious) if task_ious else None,
                "iou_mean": mean(task_ious) if task_ious else None,
                "exact_boxes": task_exact,
                "matched_boxes": len(task_ious),
                "unmatched_participant_1": task_unmatched_left,
                "unmatched_participant_2": task_unmatched_right,
            }
        )
        if (
            not class_equal
            or task_unmatched_left
            or task_unmatched_right
            or task_exact != len(task_ious)
        ):
            differing_tasks.append(
                {
                    "source_id": source_id,
                    "image": left_task.image_url,
                    "participant_1_classes": left_classes,
                    "participant_2_classes": right_classes,
                    "matched_ious": task_ious,
                    "unmatched_participant_1": task_unmatched_left,
                    "unmatched_participant_2": task_unmatched_right,
                }
            )

    class_matches = sum(a == b for a, b in zip(single_left, single_right))
    class_matrix = {
        row: {
            column: sum(a == row and b == column for a, b in zip(single_left, single_right))
            for column in ALLOWED_LABELS
        }
        for row in ALLOWED_LABELS
    }
    thresholds = (0.50, 0.75, 0.90, 0.95)
    threshold_summary = {
        f"{threshold:.2f}": {
            "count": sum(value >= threshold for value in ious),
            "share": sum(value >= threshold for value in ious) / len(ious) if ious else None,
        }
        for threshold in thresholds
    }
    task_rows.sort(key=lambda item: (float("inf") if item["iou_min"] is None else item["iou_min"], item["source_id"]))
    comparison = {
        "shared_source_ids": len(shared),
        "only_participant_1": only_left,
        "only_participant_2": only_right,
        "same_image_urls": sum(
            left.tasks[source_id].image_url == right.tasks[source_id].image_url for source_id in shared
        ),
        "class_multiset_agreement_tasks": class_multiset_agreement,
        "single_label_tasks": len(single_left),
        "single_label_class_matches": class_matches,
        "single_label_class_mismatches": len(single_left) - class_matches,
        "percentage_agreement": class_matches / len(single_left) if single_left else None,
        "percentage_disagreement": 1 - class_matches / len(single_left) if single_left else None,
        "cohens_kappa": cohens_kappa(single_left, single_right),
        "class_agreement_matrix": class_matrix,
        "matched_boxes": len(ious),
        "exact_box_matches": exact_box_matches,
        "differing_box_matches": len(ious) - exact_box_matches,
        "unmatched_boxes_participant_1": unmatched_left,
        "unmatched_boxes_participant_2": unmatched_right,
        "iou_min": min(ious) if ious else None,
        "iou_max": max(ious) if ious else None,
        "iou_mean": mean(ious) if ious else None,
        "iou_median": median(ious) if ious else None,
        "iou_std_population": pstdev(ious) if ious else None,
        "iou_at_least_0_5": sum(value >= 0.5 for value in ious),
        "iou_at_least_0_75": sum(value >= 0.75 for value in ious),
        "iou_at_least_0_9": sum(value >= 0.9 for value in ious),
        "iou_at_least_0_95": sum(value >= 0.95 for value in ious),
        "iou_thresholds": threshold_summary,
        "iou_by_class": {
            label: {
                "count": len(values),
                "mean": mean(values) if values else None,
                "median": median(values) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "std_population": pstdev(values) if values else None,
            }
            for label, values in per_class_ious.items()
        },
        "iou_values": ious,
        "lowest_iou_tasks": task_rows[:10],
        "differing_tasks": differing_tasks,
        "metadata_overlap": dict(metadata_overlap),
    }
    return comparison


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def format_number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(summary: dict[str, Any]) -> str:
    first, second = summary["exports"]
    comparison = summary["comparison"]
    class_rows = "\n".join(
        f"| `{label}` | {first['class_distribution'][label]} | {second['class_distribution'][label]} |"
        for label in ALLOWED_LABELS
    )
    matrix = comparison["class_agreement_matrix"]
    matrix_rows = "\n".join(
        f"| `{row}` | " + " | ".join(str(matrix[row][column]) for column in ALLOWED_LABELS) + " |"
        for row in ALLOWED_LABELS
    )
    per_class_rows = "\n".join(
        f"| `{label}` | {values['count']} | {format_number(values['mean'], 6)} | "
        f"{format_number(values['median'], 6)} | {format_number(values['min'], 6)} | "
        f"{format_number(values['max'], 6)} |"
        for label, values in comparison["iou_by_class"].items()
    )
    threshold_rows = "\n".join(
        f"| ≥ {threshold} | {values['count']} | "
        f"{format_number(values['share'] * 100 if values['share'] is not None else None, 1)}% |"
        for threshold, values in comparison["iou_thresholds"].items()
    )
    lowest_rows = "\n".join(
        f"| `{Path(item['image']).name}` | {', '.join(item['participant_1_classes'])} | "
        f"{format_number(item['iou_min'], 6)} |"
        for item in comparison["lowest_iou_tasks"]
    ) or "| — | — | — |"
    result_text = (
        "Критических ошибок не обнаружено."
        if not summary["errors"]
        else f"Обнаружено критических ошибок: {len(summary['errors'])}."
    )
    return f"""# Контроль качества ручной разметки HaGRID

Проверены актуальные JSON-экспорты Label Studio для одинакового набора из 200 дополнительных изображений классов `like`, `dislike`, `palm` и `fist`. Записи сопоставлены по `source_id`, а координаты интерпретированы как проценты от фактических размеров изображений.

| Показатель | Участник 1 | Участник 2 |
| --- | ---: | ---: |
| Задач | {first['tasks']} | {second['tasks']} |
| Уникальных изображений | {first['unique_images']} | {second['unique_images']} |
| Активных аннотаций | {first['active_annotations']} | {second['active_annotations']} |
| Итоговых bbox | {first['selected_boxes']} | {second['selected_boxes']} |
| Задач без активной аннотации | {first['tasks_without_active_annotations']} | {second['tasks_without_active_annotations']} |
| Нечитаемых/отсутствующих изображений | {first['missing_or_unreadable_images']} | {second['missing_or_unreadable_images']} |
| Несовпадений фактических размеров | {first['image_dimension_mismatches']} | {second['image_dimension_mismatches']} |

## Распределение и согласованность классов

| Класс | Участник 1 | Участник 2 |
| --- | ---: | ---: |
{class_rows}

| Метрика | Результат |
| --- | ---: |
| Совпадающие классы | {comparison['single_label_class_matches']} |
| Различающиеся классы | {comparison['single_label_class_mismatches']} |
| Доля совпадений | {format_number(comparison['percentage_agreement'] * 100 if comparison['percentage_agreement'] is not None else None, 1)}% |
| Cohen's Kappa | {format_number(comparison['cohens_kappa'], 6)} |

Матрица: строки — участник 1, столбцы — участник 2.

| Участник 1 / Участник 2 | `like` | `dislike` | `palm` | `fist` |
| --- | ---: | ---: | ---: | ---: |
{matrix_rows}

![Распределения и матрица классов](figures/hagrid_annotation_class_agreement.png)

## Согласованность bounding boxes

| Метрика | Результат |
| --- | ---: |
| Сопоставленных bbox | {comparison['matched_boxes']} |
| Полностью идентичных bbox | {comparison['exact_box_matches']} |
| Различающихся bbox | {comparison['differing_box_matches']} |
| Mean IoU | {format_number(comparison['iou_mean'], 6)} |
| Median IoU | {format_number(comparison['iou_median'], 6)} |
| Minimum IoU | {format_number(comparison['iou_min'], 6)} |
| Maximum IoU | {format_number(comparison['iou_max'], 6)} |
| Стандартное отклонение IoU (population) | {format_number(comparison['iou_std_population'], 6)} |

| Порог IoU | Изображений | Доля |
| --- | ---: | ---: |
{threshold_rows}

### IoU по классам

| Класс | N | Mean | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
{per_class_rows}

![Распределение IoU и средние по классам](figures/hagrid_annotation_iou.png)

### Наименьшие IoU

| Изображение | Класс | IoU |
| --- | --- | ---: |
{lowest_rows}

Публикуемая схема показывает рамки в координатах исходных кадров без фотопикселей: фактические изображения были доступны и проверены локально, но не включены в отчёт из-за неподтверждённых условий распространения производного архива.

![Сравнение рамок участников](figures/hagrid_bbox_comparison_examples.png)

Все выбранные bbox имеют допустимые классы и положительную площадь, находятся в границах изображения и используют размеры, совпадающие с фактическими файлами. {result_text}
"""


def save_class_figure(first: ParsedExport, second: ParsedExport, comparison: dict[str, Any], path: Path) -> None:
    positions = list(range(len(ALLOWED_LABELS)))
    first_values = [first.summary["class_distribution"][label] for label in ALLOWED_LABELS]
    second_values = [second.summary["class_distribution"][label] for label in ALLOWED_LABELS]
    matrix = comparison["class_agreement_matrix"]
    matrix_values = [[matrix[row][column] for column in ALLOWED_LABELS] for row in ALLOWED_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    width = 0.36
    axes[0].bar([value - width / 2 for value in positions], first_values, width, label="Участник 1", color="#4C78A8")
    axes[0].bar([value + width / 2 for value in positions], second_values, width, label="Участник 2", color="#F28E2B")
    axes[0].set(title="Распределение классов", ylabel="Изображений", xticks=positions, xticklabels=ALLOWED_LABELS)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.2)
    image = axes[1].imshow(matrix_values, cmap="Blues", vmin=0)
    for row in positions:
        for column in positions:
            axes[1].text(column, row, matrix_values[row][column], ha="center", va="center")
    axes[1].set(title="Матрица согласованности классов", xlabel="Участник 2", ylabel="Участник 1", xticks=positions, yticks=positions, xticklabels=ALLOWED_LABELS, yticklabels=ALLOWED_LABELS)
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_iou_figure(comparison: dict[str, Any], path: Path) -> None:
    values = comparison["iou_values"]
    means = [comparison["iou_by_class"][label]["mean"] for label in ALLOWED_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(values, bins=20, color="#4C78A8", edgecolor="white")
    for threshold in (0.90, 0.95):
        axes[0].axvline(threshold, linestyle="--", linewidth=1.2, label=f"IoU={threshold:.2f}")
    axes[0].set(title="Распределение IoU", xlabel="IoU", ylabel="Изображений")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.2)
    bars = axes[1].bar(ALLOWED_LABELS, means, color=["#59A14F", "#E15759", "#4C78A8", "#B279A2"])
    axes[1].bar_label(bars, labels=[f"{value:.3f}" for value in means], padding=3)
    axes[1].set(title="Средний IoU по классам", ylabel="Mean IoU", ylim=(0.85, 1.0))
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_examples_figure(left: ParsedExport, right: ParsedExport, image_root: Path, comparison: dict[str, Any], path: Path) -> None:
    del image_root  # Фотопиксели не публикуются до подтверждения лицензии производного архива.
    examples = comparison["lowest_iou_tasks"][:4]
    if not examples:
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(4.5 * len(examples), 4.8))
    if len(examples) == 1:
        axes = [axes]
    for axis, item in zip(axes, examples):
        source_id = item["source_id"]
        image_name = image_name_from_url(left.tasks[source_id].image_url)
        if image_name is None:
            axis.axis("off")
            continue
        reference_box = left.tasks[source_id].boxes[0]
        width, height = reference_box.original_width, reference_box.original_height
        axis.set_facecolor("#F4F4F4")
        for participant, task, color in (("Участник 1", left.tasks[source_id], "#00E5FF"), ("Участник 2", right.tasks[source_id], "#FF3D00")):
            for box in task.boxes:
                axis.add_patch(Rectangle((box.x / 100 * width, box.y / 100 * height), box.width / 100 * width, box.height / 100 * height, fill=False, edgecolor=color, linewidth=2, label=participant))
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        axis.legend(unique.values(), unique.keys(), fontsize=7, loc="lower right")
        axis.set_title(f"{image_name}\nIoU={item['iou_min']:.3f}")
        axis.set(xlim=(0, width), ylim=(height, 0), xlabel="x, px", ylabel="y, px")
        axis.set_aspect("equal")
        axis.grid(alpha=0.15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    image_root = args.image_root.expanduser().resolve()
    image_size_cache: dict[str, tuple[int, int]] = {}
    first = parse_export(
        args.participant_1,
        image_root,
        args.expected_tasks,
        args.expected_per_class,
        args.bbox_tolerance_percent,
        image_size_cache,
    )
    second = parse_export(
        args.participant_2,
        image_root,
        args.expected_tasks,
        args.expected_per_class,
        args.bbox_tolerance_percent,
        image_size_cache,
    )
    comparison = compare_exports(first, second)
    errors = [f"participant_1: {item}" for item in first.errors] + [
        f"participant_2: {item}" for item in second.errors
    ]
    if comparison["only_participant_1"] or comparison["only_participant_2"]:
        errors.append("the two exports do not contain the same source_id set")
    warnings = [f"participant_1: {item}" for item in first.warnings] + [
        f"participant_2: {item}" for item in second.warnings
    ]
    warnings.append(
        "shared Label Studio IDs and timestamps do not prove annotator identity or independent work"
    )
    summary = {
        "status": "PASSED" if not errors else "FAILED",
        "protocol": {
            "expected_tasks": args.expected_tasks,
            "expected_per_class": args.expected_per_class,
            "allowed_labels": list(ALLOWED_LABELS),
            "bbox_tolerance_percent": args.bbox_tolerance_percent,
            "active_annotation_selection": "latest updated_at, then created_at, then JSON position",
            "iou_matching": "maximum total IoU within each class",
        },
        "exports": [first.summary, second.summary],
        "comparison": comparison,
        "errors": errors,
        "warnings": warnings,
    }

    output_json = args.output_json.expanduser().resolve()
    output_lowest_iou = args.output_lowest_iou.expanduser().resolve()
    output_report = args.output_report.expanduser().resolve()
    output_class_figure = args.output_class_figure.expanduser().resolve()
    output_iou_figure = args.output_iou_figure.expanduser().resolve()
    output_examples_figure = args.output_examples_figure.expanduser().resolve()
    for path in (
        output_json,
        output_lowest_iou,
        output_report,
        output_class_figure,
        output_iou_figure,
        output_examples_figure,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with output_lowest_iou.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "source_id",
                "image",
                "class_participant_1",
                "class_participant_2",
                "iou_min",
                "iou_mean",
                "exact_boxes",
                "matched_boxes",
            ),
        )
        writer.writeheader()
        for item in comparison["lowest_iou_tasks"]:
            writer.writerow(
                {
                    "source_id": item["source_id"],
                    "image": Path(item["image"]).name,
                    "class_participant_1": ";".join(item["participant_1_classes"]),
                    "class_participant_2": ";".join(item["participant_2_classes"]),
                    "iou_min": item["iou_min"],
                    "iou_mean": item["iou_mean"],
                    "exact_boxes": item["exact_boxes"],
                    "matched_boxes": item["matched_boxes"],
                }
            )
    output_report.write_text(render_markdown(summary), encoding="utf-8")
    save_class_figure(first, second, comparison, output_class_figure)
    save_iou_figure(comparison, output_iou_figure)
    save_examples_figure(first, second, image_root, comparison, output_examples_figure)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_json": display_path(output_json),
                "output_report": display_path(output_report),
                "tasks": [first.summary.get("tasks"), second.summary.get("tasks")],
                "class_matches": comparison["single_label_class_matches"],
                "matched_boxes": comparison["matched_boxes"],
                "differing_tasks": len(comparison["differing_tasks"]),
                "errors": errors,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
