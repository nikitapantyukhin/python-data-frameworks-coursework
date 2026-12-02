"""Проверить ручной отбор 200 изображений и подготовить пустые задачи Label Studio."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "hagrid_manual_enrichment.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
TARGET_CLASSES = ("like", "dislike", "palm", "fist")
MANIFEST_COLUMNS = (
    "task_id",
    "image_name",
    "source_id",
    "canonical_class",
    "source_relative_path",
    "sha256",
    "dhash_64",
    "width",
    "height",
    "exif_orientation",
)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    source = config.get("source", {})
    if source.get("dataset_url") != "https://huggingface.co/datasets/CNGR/CN_Gesture_Recognition":
        raise ValueError("unexpected source dataset URL")
    if str(source.get("license", "")).lower() != "mit":
        raise ValueError("source license must be MIT")
    mapping = config.get("class_mapping")
    expected_mapping = {
        "thumbs_up": "like",
        "thumbs_down": "dislike",
        "palm": "palm",
        "fist_up": "fist",
    }
    if mapping != expected_mapping:
        raise ValueError("class_mapping must match the four source class directories")
    return config


def load_selection_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(MANIFEST_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"manifest is missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("selection manifest is empty")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as image:
        grayscale = ImageOps.exif_transpose(image).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
        pixels = list(grayscale.getdata())
    value = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for column in range(hash_size):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return value


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def build_blank_task(task_id: int, image_name: str, source_id: str) -> dict[str, Any]:
    return {
        "id": task_id,
        "data": {
            "image": f"/data/local-files/?d=images/{image_name}",
            "source_id": source_id,
        },
    }


def label_studio_config() -> str:
    return (ROOT / "configs" / "label_studio_hagrid.xml").read_text(encoding="utf-8")


DEFAULT_SOURCE_ROOT = ROOT / "data" / "raw" / "cn_gesture_recognition"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "hagrid_manual_enrichment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def write_if_changed(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == payload:
        return "unchanged"
    path.write_bytes(payload)
    return "written"


def copy_if_needed(source: Path, destination: Path, expected_sha256: str) -> str:
    if destination.is_file():
        if sha256_file(destination) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for existing {destination}")
        return "unchanged"
    if not source.is_file():
        raise FileNotFoundError(
            f"Не найден {destination.name}; для восстановления нужен исходный файл {source}"
        )
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"SHA-256 source mismatch for {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return "copied"


def validate_row(row: dict[str, str], image_path: Path) -> None:
    if row["canonical_class"] not in TARGET_CLASSES:
        raise ValueError(f"unknown class for {row['image_name']}: {row['canonical_class']}")
    if sha256_file(image_path) != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {row['image_name']}")
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        size = ImageOps.exif_transpose(image).size
        orientation = int(image.getexif().get(274, 1))
    if size != (int(row["width"]), int(row["height"])):
        raise ValueError(f"dimension mismatch for {row['image_name']}")
    if orientation != int(row["exif_orientation"]):
        raise ValueError(f"EXIF orientation mismatch for {row['image_name']}")
    if f"{image_dhash(image_path):016x}" != row["dhash_64"].lower():
        raise ValueError(f"dHash mismatch for {row['image_name']}")


def tracking_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {
            "participant_id": participant,
            "task_id": row["task_id"],
            "image_name": row["image_name"],
            "annotation_mode": "",
            "started_at": "",
            "finished_at": "",
            "duration_seconds": "",
            "bbox_review_status": "",
            "notes": "",
        }
        for participant in ("participant_1", "participant_2")
        for row in rows
    ]


def csv_payload(rows: list[dict[str, str]]) -> bytes:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def main() -> int:
    args = parse_args()
    config = load_config(args.config.expanduser().resolve())
    output = args.output_dir.expanduser().resolve()
    source_root = args.source_root.expanduser().resolve()
    manifest = (
        args.manifest.expanduser().resolve()
        if args.manifest
        else output / "manifests" / config["selection"]["manifest_name"]
    )
    rows = load_selection_manifest(manifest)
    quota = int(config["selection"]["images_per_class"])
    expected_total = int(config["selection"]["expected_total"])
    counts = Counter(row["canonical_class"] for row in rows)
    if len(rows) != expected_total or counts != Counter({name: quota for name in TARGET_CLASSES}):
        raise ValueError(f"unexpected class quotas: rows={len(rows)}, classes={dict(counts)}")
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate task_id in selection manifest")
    if len({row["image_name"] for row in rows}) != len(rows):
        raise ValueError("duplicate image_name in selection manifest")
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate source_id in selection manifest")
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("duplicate selected image content")

    copy_status: Counter[str] = Counter()
    for row in rows:
        destination = output / "images" / row["image_name"]
        relative = row["source_relative_path"].strip()
        if destination.is_file():
            copy_status[copy_if_needed(destination, destination, row["sha256"])] += 1
        elif relative:
            copy_status[copy_if_needed(source_root / relative, destination, row["sha256"])] += 1
        else:
            raise FileNotFoundError(
                f"Не найден {destination}; manifest не содержит source_relative_path для восстановления"
            )
        validate_row(row, destination)

    tasks = [
        build_blank_task(int(row["task_id"]), row["image_name"], row["source_id"])
        for row in rows
    ]
    manifests = output / "manifests"
    writes = {
        "label_studio_tasks_blank.json": write_if_changed(
            manifests / "label_studio_tasks_blank.json",
            (json.dumps(tasks, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        ),
        "label_studio_config.xml": write_if_changed(
            manifests / "label_studio_config.xml", label_studio_config().encode("utf-8")
        ),
    }
    tracking = manifests / "annotation_tracking_template.csv"
    if not tracking.exists():
        writes[tracking.name] = write_if_changed(tracking, csv_payload(tracking_rows(rows)))
    else:
        writes[tracking.name] = "preserved"

    result: dict[str, Any] = {
        "status": "PASSED",
        "source": config["source"]["dataset_url"],
        "license": config["source"]["license"],
        "selected_images": len(rows),
        "selected_by_class": dict(sorted(counts.items())),
        "image_files": dict(sorted(copy_status.items())),
        "writes": writes,
        "annotations_created": 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
