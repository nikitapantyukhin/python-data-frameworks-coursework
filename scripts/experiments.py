"""Варианты A–E, групповые разбиения и связи синтетики с родителями."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, math, os, random
import numpy as np
from PIL import Image, ImageOps
from scripts.common import ROOT, SEED, CLASSES, VARIANTS, require, read_jsonl, write_json, write_jsonl, sha256, load_catalog

OUTPUT = ROOT/'data/processed/experiments'
from scripts.hagrid.prepare import MANUAL_RULE
def dedup_key(text):
    # Text-only dependency must not be required by the HaGRID transfer kit.
    from scripts.fastfood.augment import dedup_key as implementation
    return implementation(text)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def xywh_to_yolo(box):
    """HaGRID top-left normalized xywh -> YOLO center normalized xywh."""
    require(len(box) == 4, "bbox must have four coordinates")
    x, y, w, h = map(float, box)
    require(all(math.isfinite(v) for v in (x, y, w, h)), "nonfinite bbox")
    require(x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 1 + 1e-8 and y + h <= 1 + 1e-8, "bbox outside image")
    return [x + w / 2, y + h / 2, w, h]


def select_control(rows, size, classes, methods, seed):
    """Random, input-order independent, balanced class×method round-robin.

    If a cell is exhausted, distribute its remaining quota over other cells.
    No quality scores, lengths, perplexities or images enter the selection.
    """
    require(0 <= size <= len(rows), "insufficient eligible synthetic records for volume control")
    cells = {(c, m): [] for c in classes for m in methods}
    for row in rows:
        require((row["label"], row["method"]) in cells, "unexpected control stratum")
        cells[row["label"], row["method"]].append(row)
    rng = random.Random(seed)
    for values in cells.values():
        values.sort(key=lambda r: r["source_id"])
        rng.shuffle(values)
    chosen = []
    while len(chosen) < size:
        available = [key for key, values in cells.items() if values]
        rng.shuffle(available)
        for key in available:
            if len(chosen) == size:
                break
            chosen.append(cells[key].pop())
    return sorted(chosen, key=lambda r: r["source_id"])


def related_tokens(row, dataset):
    """Known dependency edges; no unverifiable annotator/author identity inferred."""
    tokens = {"id:" + row["source_id"], "group:" + row["group_id"]}
    if dataset == "fastfood":
        tokens.add("text:" + dedup_key(row["text"]))
    else:
        for field in ("user_id", "sha256", "pixel_sha256"):
            if row.get(field):
                tokens.add(field + ":" + row[field])
    return tokens


def assign_groups(original, manual, dataset):
    """Transitive closure of saved groups, identity and known duplicate edges."""
    rows = original + manual
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for token in sorted(related_tokens(row, dataset)):
            if token in seen:
                a, b = root(i), root(seen[token])
                parent[max(a, b)] = min(a, b)
            seen[token] = i
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[root(i)].append(row["source_id"])
    keys = {k: "cv:" + hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest()[:24] for k, v in members.items()}
    for i, row in enumerate(rows):
        row["cv_group_id"] = keys[root(i)]


def load_fastfood():
    import pandas as pd
    base = ROOT / "data/processed/fastfood_experiment"
    original = pd.read_csv(base / "original.csv", keep_default_na=False).to_dict("records")
    manual = pd.read_csv(base / "manual.csv", keep_default_na=False).to_dict("records")
    manual = [r for r in manual if r["source_type"] == "otzyvru"]
    synthetic = sum((read_jsonl(ROOT / f"data/synthetic/fastfood/{m}.jsonl") for m in ("synonym_replacement", "llm_paraphrasing")), [])
    def convert(row, source):
        result = {k: row[k] for k in ("source_id", "text", "group_id", "split")}
        result.update(label=int(row["label"]), source=source,
                      method=row.get("augmentation_method", "none"))
        for field in ("parent_source_id", "source_page_url", "source_site"):
            if row.get(field):
                result[field] = row[field]
        return result
    original = [convert(r, "original") for r in original]
    manual = [convert(r, "manual") for r in manual]
    synthetic = [convert(r, "synthetic") for r in synthetic]
    require(len(original) == 1000 and len(manual) == 200 and len(synthetic) == 1000, "unexpected Fast Food inputs")
    # Existing adjudication is consumed verbatim; do not re-adjudicate otzyvru:15.
    require(next(r for r in manual if r["source_id"] == "otzyvru:15")["label"] == 1, "preserved otzyvru:15 decision changed")
    return original, manual, synthetic, {"manual_rule": "existing_manual.csv_with_preserved_otzyvru:15_adjudication"}


def statistics(rows):
    result = {"size": len(rows), "classes": dict(sorted(Counter(str(r["label"]) for r in rows).items())),
            "sources": dict(sorted(Counter(r["source"] for r in rows).items())),
            "methods": dict(sorted(Counter(r["method"] for r in rows).items())),
            "class_method": dict(sorted(Counter(f'{r["label"]}/{r["method"]}' for r in rows).items()))}
    if rows and "bboxes" in rows[0]:
        result.update(objects=sum(len(r["bboxes"]) for r in rows),
                      object_classes=dict(sorted(Counter(c for r in rows for c in r["labels"]).items())))
    return result


def variants(real, manual, synthetic, control, dataset=None):
    parts = {"A": real, "B": real + manual, "C": real + synthetic,
             "D": real + manual + synthetic, "E": real + control}
    if dataset == 'fastfood':
        parts['F'] = real + manual + control
    return parts


def extend_fastfood_scope(catalog, scope):
    """Append the saved E supplement to B, preserving both saved orders."""
    base = set(scope['variants']['A'])
    scope['variants']['F'] = scope['variants']['B'] + [i for i in scope['variants']['E'] if i not in base]
    by_id = {r['source_id']: r for r in catalog}
    scope['statistics']['F'] = statistics([by_id[i] for i in scope['variants']['F']])
    scope['audit'] = audit_scope(catalog, scope, 'fastfood')
    return scope


def audit_scope(catalog, scope, dataset):
    """Check stored compositions independently, including complete eligibility."""
    if dataset == 'hagrid' and scope.get('protocol_version') == 'hagrid_v2_mixed':
        from scripts.hagrid.mixed import audit_scope as audit_mixed_scope
        return audit_mixed_scope(catalog, scope)
    if dataset == 'hagrid' and scope.get('protocol_version') == 'hagrid_v2':
        from scripts.hagrid.protocol import audit_scope as audit_v2_scope
        return audit_v2_scope(catalog, scope)
    by_id = {r["source_id"]: r for r in catalog}
    require(len(by_id) == len(catalog), "duplicate catalog ID")
    ids = scope["variants"]
    require(set(ids) == set(VARIANTS) or
            (dataset == 'fastfood' and set(ids) == set('ABCDEF')), "invalid dataset variants")
    eval_ids = scope["evaluation"]
    require(len(eval_ids) == len(set(eval_ids)), "duplicate evaluation IDs")
    evaluation = [by_id[i] for i in eval_ids]
    require(all(r["source"] == "original" for r in evaluation), "non-real evaluation")
    blocked_ids = eval_ids + scope.get("excluded_holdout", [])
    blocked = [by_id[i] for i in blocked_ids]
    blocked_groups = {r["cv_group_id"] for r in blocked}
    blocked_tokens = set().union(*(related_tokens(r, dataset) for r in blocked)) if blocked else set()
    real = set(ids["A"])
    require(all(by_id[i]["source"] == "original" and by_id[i]["split"] == "train" for i in real), "invalid original training")
    manual = set(ids["B"]) - real
    synthetic = set(ids["C"]) - real
    control = set(ids["E"]) - real
    require(set(ids["B"]) == real | manual and set(ids["D"]) == real | manual | synthetic, "variant composition mismatch")
    require(control <= synthetic and len(control) == len(manual), "volume control mismatch")
    if 'F' in ids:
        require(ids['F'] == ids['B'] + [i for i in ids['E'] if i not in real],
                'F must reuse the exact ordered B manual and E synthetic supplements')
    eligible_manual = {r["source_id"] for r in catalog if r["source"] == "manual" and r["cv_group_id"] not in blocked_groups}
    eligible_synthetic = {r["source_id"] for r in catalog if r["source"] == "synthetic" and r["parent_source_id"] in real and r["cv_group_id"] not in blocked_groups}
    require(manual == eligible_manual and synthetic == eligible_synthetic, "incomplete/invalid eligible supplements")
    classes = (0, 1) if dataset == "fastfood" else CLASSES
    methods = ("synonym_replacement", "llm_paraphrasing") if dataset == "fastfood" else ("geometric", "photometric")
    for name, train_ids in ids.items():
        require(len(train_ids) == len(set(train_ids)), "duplicate train IDs")
        for sid in train_ids:
            r = by_id[sid]
            require(r["cv_group_id"] not in blocked_groups and not related_tokens(r, dataset) & blocked_tokens, f"leakage in {name}: {sid}")
            if r["source"] == "synthetic":
                p = by_id[r["parent_source_id"]]
                require(p["source_id"] in real and p["split"] == "train", "held-out parent")
                require(r["group_id"] == p["group_id"] and r["cv_group_id"] == p["cv_group_id"] and r["label"] == p["label"], "incorrect inherited group/label")
                if dataset == "hagrid":
                    require(r["user_id"] == p["user_id"], "incorrect inherited user")
    require(all(by_id[i]["source"] == "manual" and by_id[i]["split"] == "train" for i in manual), "invalid H source")
    expected_control = select_control([by_id[i] for i in sorted(synthetic)], len(manual), classes, methods, scope["seed"])
    require(control == {r["source_id"] for r in expected_control}, "control does not reproduce saved random seed")
    return {"passed": True, "checked_variants": len(ids), "evaluation_size": len(evaluation),
            "H": len(manual), "S": len(synthetic), "S_control": len(control),
            "excluded_synthetic": sum(r["source"] == "synthetic" for r in catalog) - len(synthetic),
            "evaluation_sha256": hashlib.sha256("\n".join(eval_ids).encode()).hexdigest(),
            "scope": "known IDs, groups, users, exact hashes/texts and saved related-image groups; unknown manual identities cannot be certified"}


def make_scope(catalog, real, evaluation, holdout, classes, methods, seed, dataset):
    blocked = {r["cv_group_id"] for r in evaluation + holdout}
    parent_ids = {r["source_id"] for r in real}
    manual = [r for r in catalog if r["source"] == "manual" and r["cv_group_id"] not in blocked]
    synthetic = [r for r in catalog if r["source"] == "synthetic" and r["parent_source_id"] in parent_ids and r["cv_group_id"] not in blocked]
    control = select_control(synthetic, len(manual), classes, methods, seed)
    parts = variants(real, manual, synthetic, control, dataset)
    scope = {"seed": seed, "evaluation": [r["source_id"] for r in evaluation],
             "excluded_holdout": [r["source_id"] for r in holdout],
             "variants": {k: [r["source_id"] for r in v] for k, v in parts.items()},
             "statistics": {k: statistics(v) for k, v in parts.items()},
             "evaluation_statistics": statistics(evaluation)}
    scope["audit"] = audit_scope(catalog, scope, dataset)
    return scope


def build_plan(dataset, output, seed=SEED):
    require(Path(output).resolve()!=OUTPUT.resolve(), 'Сохранённые разбиения не перезаписываются')
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    original, manual, synthetic, info = load_fastfood() if dataset == "fastfood" else load_hagrid()
    assign_groups(original, manual, dataset)
    parents = {r["source_id"]: r for r in original}
    for r in synthetic:
        require(r["parent_source_id"] in parents, "missing parent")
        p = parents[r["parent_source_id"]]
        require(r["group_id"] == p["group_id"] and p["split"] == "train", "invalid synthetic ancestry")
        r["cv_group_id"] = p["cv_group_id"]
    catalog = sorted(original + manual + synthetic, key=lambda r: r["source_id"])
    classes = (0, 1) if dataset == "fastfood" else CLASSES
    methods = ("synonym_replacement", "llm_paraphrasing") if dataset == "fastfood" else ("geometric", "photometric")
    train, validation, test = [[r for r in original if r["split"] == split] for split in ("train", "validation", "test")]
    expected = (700, 150, 150) if dataset == "fastfood" else (2775, 610, 615)
    require(tuple(map(len, (train, validation, test))) == expected, "existing split size changed")
    for a, b in ((train, validation), (train, test), (validation, test)):
        require(not {r["cv_group_id"] for r in a} & {r["cv_group_id"] for r in b}, "saved holdout has known dependency")
    final = make_scope(catalog, train, test, validation, classes, methods, seed, dataset)
    final["validation"] = [r["source_id"] for r in validation]
    cv = []
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (tr, ev) in enumerate(splitter.split(np.zeros(len(train)), [r["label"] for r in train], [r["cv_group_id"] for r in train]), 1):
        scope = make_scope(catalog, [train[i] for i in tr], [train[i] for i in ev], validation + test,
                           classes, methods, seed + fold, dataset)
        scope["fold"] = fold
        cv.append(scope)
    require(Counter(sid for scope in cv for sid in scope["evaluation"]) == Counter(r["source_id"] for r in train), "CV evaluation must partition original train once")
    source_paths = (["data/processed/fastfood_experiment/original.csv", "data/processed/fastfood_experiment/manual.csv",
                     "data/synthetic/fastfood/synonym_replacement.jsonl", "data/synthetic/fastfood/llm_paraphrasing.jsonl",
                     "data/annotations/fastfood/fastfood_labeled_participant_1.json", "data/annotations/fastfood/fastfood_labeled_participant_2.json"]
                    if dataset == "fastfood" else ["data/processed/hagrid_experiment/original.jsonl", "data/synthetic/hagrid/annotations.jsonl",
                     "data/annotations/hagrid/hagrid_labeled_participant_1.json", "data/annotations/hagrid/hagrid_labeled_participant_2.json",
                     "data/processed/hagrid_manual_enrichment/manifests/manual_selection_manifest.csv", "configs/hagrid_manual_enrichment.json"])
    if dataset == "hagrid" and (ROOT / "data/annotations/hagrid/hagrid_training_final.jsonl").exists():
        source_paths += ["data/annotations/hagrid/" + name for name in ("hagrid_training_final.jsonl", "hagrid_training_final_metadata.json", "original_agreement.json")]
    names = dict(VARIANTS, F='Manual + Volume Control') if dataset == 'fastfood' else VARIANTS
    plan = {"dataset": dataset, "seed": seed, "variants": names, "info": info,
            "input_sha256": {p: sha256(ROOT / p) for p in source_paths},
            "classes": list(classes), "methods": list(methods), "final": final, "cv": cv,
            "cv_runs": 5 * len(names), "final_runs": len(names), "model_metrics_computed": False}
    destination = Path(output) / dataset
    write_jsonl(destination / "catalog.jsonl", catalog)
    write_json(destination / "plan.json", plan)
    if dataset == "fastfood":
        pd.DataFrame(catalog).to_csv(destination / "records.csv", index=False)
    else:
        for r in catalog:
            write_yolo_label(destination / "labels" / (safe_name(r["source_id"]) + ".txt"), r)
    write_json(destination / "audit.json", check_dataset(dataset, output))
    return plan


def safe_name(sid):
    return hashlib.sha256(sid.encode()).hexdigest()


def write_yolo_label(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{b[0]} " + " ".join(f"{v:.10f}" for v in b[1:]) + "\n" for b in row["yolo_boxes"]), encoding="utf-8")


def check_dataset(dataset, output=OUTPUT):
    destination = Path(output) / dataset
    catalog = read_jsonl(destination / "catalog.jsonl")
    plan = json.loads((destination / "plan.json").read_text())
    by_id = {r["source_id"]: r for r in catalog}
    for path, digest in plan["input_sha256"].items():
        require(sha256(ROOT / path) == digest, "source input changed: " + path)
    for r in catalog:
        require(r["label"] in plan["classes"], "unexpected class")
        if dataset == "hagrid":
            require(not Path(r["path"]).is_absolute() and ".." not in Path(r["path"]).parts, "nonportable image path")
            image = ROOT / r["path"]
            require(image.is_file() and sha256(image) == r["sha256"], "missing/changed image: " + r["path"])
            with Image.open(image) as opened:
                size = ImageOps.exif_transpose(opened).size if r.get("annotation_coordinate_space") == "exif_transposed_image" else opened.size
                require(size == (r["width"], r["height"]), "image dimensions changed")
            expected = [[CLASSES.index(c), *xywh_to_yolo(b)] for c, b in zip(r["labels"], r["bboxes"])]
            require(r["yolo_boxes"] == expected, "YOLO conversion mismatch")
            label_path = destination / "labels" / (safe_name(r["source_id"]) + ".txt")
            actual = [[float(v) for v in line.split()] for line in label_path.read_text().splitlines()]
            require(np.allclose(actual, expected, atol=1e-9, rtol=0), "stored YOLO label mismatch")
        else:
            require(bool(dedup_key(r["text"])), "empty review")
    audits = []
    for scope in [plan["final"], *plan["cv"]]:
        require(scope["statistics"] == {k: statistics([by_id[i] for i in ids]) for k, ids in scope["variants"].items()}, "stored statistics mismatch")
        actual_audit = audit_scope(catalog, scope, dataset)
        require(actual_audit == scope["audit"], "stored leakage audit mismatch")
        audits.append(actual_audit)
    if dataset == "fastfood":
        require(len({dedup_key(r["text"]) for r in catalog}) == len(catalog), "duplicate normalized review")
    train_ids, validation_ids, test_ids = [{r["source_id"] for r in catalog if r["source"] == "original" and r["split"] == split} for split in ("train", "validation", "test")]
    require(set(plan["final"]["variants"]["A"]) == train_ids, "final train differs from saved split")
    require(set(plan["final"]["evaluation"]) == test_ids and set(plan["final"]["validation"]) == validation_ids, "final evaluation differs from saved split")
    require(len(plan["cv"]) == 5 and Counter(i for f in plan["cv"] for i in f["evaluation"]) == Counter(train_ids), "invalid five-fold partition")
    for scope in plan["cv"]:
        require(set(scope["variants"]["A"]) | set(scope["evaluation"]) == train_ids, "CV does not partition train")
        require(set(scope["excluded_holdout"]) == validation_ids | test_ids, "CV must exclude all main holdouts")
    require(plan["final"]["validation"] == [i for i in plan["final"]["excluded_holdout"]], "validation mismatch")
    return {"passed": True, "dataset": dataset, "catalog_rows": len(catalog), "scopes": audits,
            "catalog_sha256": sha256(destination / "catalog.jsonl"), "plan_sha256": sha256(destination / "plan.json")}


def materialize_yolo(output=OUTPUT):
    """One shared symlink view for all 30 runs, never image copies.

    Ultralytics infers labels by replacing /images/ with /labels/. Absolute paths
    are only in this machine-local view; rerun after moving the repository.
    """
    destination = Path(output) / "hagrid"
    catalog = read_jsonl(destination / "catalog.jsonl")
    plan = json.loads((destination / "plan.json").read_text())
    view = destination / "yolo"
    by_id = {r["source_id"]: r for r in catalog}
    for r in catalog:
        stem = safe_name(r["source_id"])
        for folder, suffix, target in (("images", Path(r["path"]).suffix, ROOT / r["path"]),
                                       ("labels", ".txt", destination / "labels" / (stem + ".txt"))):
            link = view / folder / (stem + suffix)
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                require(link.resolve() == target.resolve(), "conflicting symlink")
            else:
                require(not link.exists(), "refusing physical image copy/conflicting file")
                link.symlink_to(os.path.relpath(target, link.parent))
    for name, scope in [("final", plan["final"]), *[(f'fold_{f["fold"]}', f) for f in plan["cv"]]]:
        folder = view / name
        folder.mkdir(parents=True, exist_ok=True)
        def image_list(filename, ids):
            path = folder / (filename + ".txt")
            # Keep symlink paths (not resolved source paths) for YOLO label lookup.
            path.write_text("".join(str(view.absolute() / "images" / (safe_name(i) + Path(by_id[i]["path"]).suffix)) + "\n" for i in ids), encoding="utf-8")
            return str(path.absolute())
        evaluation = image_list("evaluation", scope["evaluation"])
        validation = image_list("validation", scope["validation"]) if name == "final" else evaluation
        for variant, ids in scope["variants"].items():
            training = image_list(variant, ids)
            # JSON is valid YAML; avoid a dependency solely for serialization.
            write_json(folder / f"{variant}.yaml", {"path": str(view.absolute()), "train": training,
                       "val": validation, "test": evaluation, "names": dict(enumerate(CLASSES)), "nc": 4,
                       "experiment_plan": str((destination / "plan.json").absolute()),
                       "experiment_scope": name, "experiment_variant": variant,
                       "manual_reference_status": MANUAL_RULE if variant in ("B", "D") else "not_used"})
    require(all(p.is_symlink() for p in (view / "images").iterdir()), "physical copies found")
    return {"shared_image_symlinks": len(catalog), "physical_image_copies": 0, "machine_local_view": relative(view)}


def verify_yolo_data(output=OUTPUT):
    """Exercise the installed detection loader on real R/H/S, no model/metrics."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".local/ultralytics"))
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from scripts.training import yolo_train_kwargs, offline_weights
    catalog = read_jsonl(Path(output) / "hagrid/catalog.jsonl")
    rows = [next(r for r in catalog if r["source"] == source and r["label"] == label)
            for source in ("original", "manual", "synthetic") for label in CLASSES]
    for label in CLASSES:
        oriented = next(r for r in catalog if r["source"] == "manual" and r["label"] == label and r["exif_orientation"] != 1)
        if oriented not in rows:
            rows.append(oriented)
    folder = ROOT / ".local/experiments"
    folder.mkdir(parents=True, exist_ok=True)
    image_list = folder / "yolo_loader_sample.txt"
    paths = [str(Path(output).absolute() / "hagrid/yolo/images" / (safe_name(r["source_id"]) + Path(r["path"]).suffix)) for r in rows]
    image_list.write_text("\n".join(paths) + "\n", encoding="utf-8")
    settings = get_cfg(overrides=yolo_train_kwargs("not_training.yaml"))
    with offline_weights():
        dataset = YOLODataset(img_path=str(image_list), data={"names": dict(enumerate(CLASSES)), "nc": 4, "channels": 3},
                              task="detect", imgsz=640, augment=True, hyp=settings, cache=False, batch_size=8)
        by_name = {safe_name(r["source_id"]): r for r in rows}
        objects = 0
        for index, label in enumerate(dataset.labels):
            row = by_name[Path(label["im_file"]).stem]
            require(tuple(label["shape"]) == (row["height"], row["width"]), "YOLO decoded a different EXIF coordinate space")
            actual = np.column_stack([label["cls"], label["bboxes"]])
            require(np.allclose(actual, row["yolo_boxes"], atol=1e-7, rtol=0), "installed YOLO loader changed classes or boxes")
            sample = dataset[index]
            require(len(sample["cls"]) == len(row["labels"]), "preprocessing lost objects")
            require(tuple(sample["img"].shape) == (3, 640, 640), "unexpected preprocessing size")
            require(bool((sample["bboxes"] >= 0).all()) and bool((sample["bboxes"] <= 1).all()), "invalid preprocessed boxes")
            objects += len(sample["cls"])
    result = {"passed": True, "images": len(rows), "objects": objects, "sources": ["original", "manual", "synthetic"],
              "exif_oriented_images": sum(r.get("exif_orientation", 1) != 1 for r in rows),
              "classes": list(CLASSES), "preprocessing": "640x640 same resize/letterbox; optional augmentations disabled",
              "training_started": False, "model_metrics_computed": False}
    write_json(folder / "yolo_loader_check.json", result)
    return result

def load_hagrid():
    from scripts.hagrid.prepare import build_manual_annotations
    catalog,plan=load_catalog('hagrid')
    return ([r.copy() for r in catalog if r['source']=='original'], build_manual_annotations(),
            [r.copy() for r in catalog if r['source']=='synthetic'], dict(plan['info'],manual_rule=MANUAL_RULE))


def finalize_hagrid_manual(backup):
    """Synchronize Manual only; backup preserves the inputs of historical A–E runs.

    Explicit entry point: finalize_hagrid_manual(Path('.local/<existing backup>')).
    Reusing the same backup is idempotent and keeps every saved split unchanged.
    """
    from copy import deepcopy
    from scripts.hagrid.prepare import build_manual_annotations
    from scripts.hagrid.quality import refresh_manual_statistics, replace_manual_csv
    backup=Path(backup).resolve();snapshot=backup/'files'
    require(backup.is_relative_to(ROOT/'.local') and snapshot.is_dir(), 'Existing local backup required')
    folder=OUTPUT/'hagrid'
    old_catalog=read_jsonl(snapshot/'data/processed/experiments/hagrid/catalog.jsonl')
    old_plan=json.loads((snapshot/'data/processed/experiments/hagrid/plan.json').read_text())
    old_metadata=json.loads((snapshot/'data/annotations/hagrid/hagrid_training_final_metadata.json').read_text())
    config_path=ROOT/'configs/hagrid_manual_enrichment.json'
    config=json.loads(config_path.read_text())
    manual=build_manual_annotations()
    by_id={r['source_id']:r for r in manual}
    catalog=[by_id[r['source_id']] if r['source']=='manual' else r for r in old_catalog]
    current,current_plan=load_catalog('hagrid')
    require([r for r in current if r['source']!='manual']==[r for r in old_catalog if r['source']!='manual'],
            'Original/Synthetic changed since backup')
    require(current_plan['final']==old_plan['final'] and current_plan['cv']==old_plan['cv'], 'Saved splits changed')
    historical={name:{'path':relative(snapshot/'data/processed/experiments/hagrid'/name),
                      'sha256':sha256(snapshot/'data/processed/experiments/hagrid'/name)}
                for name in ['catalog.jsonl','plan.json']}
    reference=config['training_reference']
    reference.pop('participant_file',None)
    reference.update(status='averaged_participant_boxes_with_separate_technical_additions',rule=MANUAL_RULE,
        participant_files=config['label_studio']['participant_files'],
        aggregation={'coordinates':'normalized top-left xywh in EXIF-oriented image','operation':'(bbox_1 + bbox_2) / 2',
                     'matching':'source_id and class; one-to-one maximum total IoU; minimum IoU 0.5',
                     'paired_objects':200,'separate_technical_additions':3},
        historical_experiment_inputs=historical)
    write_json(config_path,config)
    final_path=ROOT/reference['final_training_file']
    write_jsonl(final_path,manual)
    write_jsonl(ROOT/'annotation/hagrid/final.jsonl',manual)
    metadata=deepcopy(old_metadata)
    inventory='200 manual images / 203 target objects; 200 means of paired participant boxes plus 3 separate assistant technical additions'
    metadata.update(manual_rule=MANUAL_RULE,training_reference=deepcopy(reference),object_inventory=inventory,
                    final_annotations_sha256=sha256(final_path),historical_experiment_inputs=historical)
    metadata_path=ROOT/'data/annotations/hagrid/hagrid_training_final_metadata.json'
    write_json(metadata_path,metadata)
    plan=deepcopy(old_plan)
    plan['info'].update(manual_rule=MANUAL_RULE,training_reference=deepcopy(reference),object_inventory=inventory,
                        historical_experiment_inputs=historical)
    for path in plan['input_sha256']:plan['input_sha256'][path]=sha256(ROOT/path)
    write_jsonl(folder/'catalog.jsonl',catalog)
    write_json(folder/'plan.json',plan)
    for row in manual:write_yolo_label(folder/'labels'/(safe_name(row['source_id'])+'.txt'),row)
    for path in (folder/'yolo').glob('*/*.yaml'):
        if path.stem in ('B','D'):
            data=json.loads(path.read_text());data['manual_reference_status']=MANUAL_RULE
            write_json(path,data)
    # Counts, class labels, all variant memberships and evaluation lists stay fixed.
    write_json(folder/'audit.json',check_dataset('hagrid'))
    records=[]
    for r in manual:
        boxes=np.asarray(r['bboxes'])
        records.append({**{k:r.get(k,'') for k in ['source_id','source','method','label','split','width','height','user_id']},
            'objects':len(boxes),'bbox_width':float(boxes[:,2].mean()),'bbox_height':float(boxes[:,3].mean()),
            'bbox_area':float((boxes[:,2]*boxes[:,3]).mean()),
            'bbox_center_x':float((boxes[:,0]+boxes[:,2]/2).mean()),'bbox_center_y':float((boxes[:,1]+boxes[:,3]/2).mean())})
    replace_manual_csv(ROOT/'results/hagrid/metadata/image_metadata.csv',records)
    examples_path=ROOT/'results/hagrid/metadata/image_examples.json'
    examples=json.loads(examples_path.read_text())
    for example in examples:
        if example['kind']=='manual':
            row=by_id[example['source_id']]
            example.update(labels=row['labels'],bboxes=row['bboxes'],annotation_rule=MANUAL_RULE)
    write_json(examples_path,examples)
    refresh_manual_statistics(manual,snapshot)
    return {'images':len(manual),'objects':sum(len(r['bboxes']) for r in manual),
            'manual_rule':MANUAL_RULE,'historical_experiment_inputs':historical,
            'catalog_sha256':sha256(folder/'catalog.jsonl'),'plan_sha256':sha256(folder/'plan.json')}

def saved_design(dataset):
    from scripts.common import read
    return read(ROOT/'results'/dataset/'metadata/design.json')

def rebuild(dataset, output):
    output=Path(output).resolve()
    require(output!=OUTPUT.resolve(), 'Сохранённые разбиения не перезаписываются')
    return build_plan(dataset,output)
