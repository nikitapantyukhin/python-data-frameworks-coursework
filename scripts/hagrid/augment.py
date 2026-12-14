"""Аффинные и фотометрические преобразования с сохранением всех целевых рук."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import hashlib, itertools, json, math, random, shutil, time
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, __version__ as PILLOW_VERSION
from scripts.fastfood.prepare import stable_hash
from scripts.hagrid.prepare import sha256_file, image_dhash
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/hagrid_synthetic.json"
METHODS = ("geometric", "photometric")
CLASSES = ("like", "dislike", "palm", "fist")
def project_annotations(row):
    """Keep every target box; no_gesture is background, other gestures exclude a frame."""
    labels, boxes = row["labels"], row["bboxes"]
    if not valid_boxes(labels, boxes, set(CLASSES) | {"no_gesture"}):
        raise ValueError("Incompatible annotation: exclude the entire image")
    ignored = [{"label":label,"bbox":box} for label,box in zip(labels,boxes) if label not in CLASSES]
    keep = [(label,box) for label,box in zip(labels,boxes) if label in CLASSES]
    if not keep or row.get("primary_class", keep[0][0]) not in {v[0] for v in keep}:
        raise ValueError("Missing primary target gesture")
    return dict(row, labels=[v[0] for v in keep], bboxes=[v[1] for v in keep],
                background_objects=ignored, annotation_policy="no_gesture_background")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path, recover_tail=False):
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeError):
            if not recover_tail or i != len(lines)-1:
                raise
            with path.open("r+b") as stream:
                stream.truncate(offset)
            print("Восстановлен незавершённый последний JSONL-ряд", flush=True)
        offset += len(line)
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def load_config(path=CONFIG):
    c = json.loads(path.read_text(encoding="utf-8"))
    if c.get("classes") != list(CLASSES) or c.get("class_to_id") != dict(zip(CLASSES,range(4))):
        raise ValueError("HaGRID working classes must be exactly like, dislike, palm, fist (IDs 0..3)")
    if c.get("additional_objects_policy") != "no_gesture_background; exclude_other_non_target_gestures; retain_metadata":
        raise ValueError("Unknown additional object policy")
    if not 0 < c["geometric_share"] < 1 or c["target_images"] < 1:
        raise ValueError("Неверный объём или доля методов")
    if set(c["split_ratios"]) != {"train", "validation", "test"} or not math.isclose(sum(c["split_ratios"].values()), 1):
        raise ValueError("Неверные доли split")
    for key, (low, high) in c["geometric"].items():
        if low > high or (key == "scale" and low <= 0):
            raise ValueError("Неверный диапазон геометрии")
    for low, high in c["photometric"].values():
        if not 0 < low <= high:
            raise ValueError("Неверный диапазон фотометрии")
    return c


def valid_boxes(labels, boxes, classes):
    if not isinstance(labels, list) or not isinstance(boxes, list) or not labels or len(labels) != len(boxes):
        return False
    if any(label not in classes for label in labels):
        return False
    try:
        b = np.asarray(boxes, dtype=float)
        return bool(b.shape == (len(labels), 4) and np.isfinite(b).all() and
                    (b[:, :2] >= 0).all() and (b[:, 2:] > 0).all() and
                    (b[:, :2] + b[:, 2:] <= 1 + 1e-12).all())
    except (TypeError, ValueError):
        return False


def pixel_hash(image):
    return hashlib.sha256(f"RGB:{image.width}x{image.height}:".encode() + image.convert("RGB").tobytes()).hexdigest()


def small_rgb(image):
    return np.asarray(image.convert("RGB").resize((16, 16), Image.Resampling.LANCZOS)).copy()


def fingerprint(path):
    with Image.open(path) as opened:
        opened.load()
        image = opened.convert("RGB")
        info = {"width": image.width, "height": image.height,
                "sha256": sha256_file(path), "pixel_sha256": pixel_hash(image),
                "dhash_64": f"{image_dhash(path):016x}",
                "bytes": path.stat().st_size, "exif_orientation": int(opened.getexif().get(274, 1))}
        return info, small_rgb(image)


def scan_source(job):
    path, record = job
    try:
        info, thumb = fingerprint(Path(path))
        record.update(info)
        if info["exif_orientation"] != 1:
            record["exclusion"] = "unsupported_exif_orientation"
        return record, thumb
    except (OSError, ValueError, SyntaxError) as error:
        record["exclusion"] = "unreadable_image"
        record["error"] = str(error)
        return record, np.zeros((16, 16, 3), dtype=np.uint8)


def hash_chunks(value, distance):
    # distance+1 непересекающихся частей: при Hamming<=distance одна часть совпадёт.
    parts = distance + 1
    for i in range(parts):
        start, stop = i*64//parts, (i+1)*64//parts
        yield i, (value >> start) & ((1 << (stop-start))-1)


def near_candidates(value, buckets, distance):
    result = set()
    for key in hash_chunks(value, distance):
        result.update(buckets.get(key, ()))
    return result


def add_hash(index, value, buckets, distance):
    for key in hash_chunks(value, distance):
        buckets[key].append(index)


def close_image(a_hash, a_thumb, b_hash, b_thumb, c):
    return ((a_hash ^ b_hash).bit_count() <= c["near_duplicate_hamming"] and
            np.abs(a_thumb.astype(float)-b_thumb.astype(float)).mean()/255 <= c["near_duplicate_rgb_mae"])


def group_sources(rows, thumbs, c):
    """Объединить user_id, точные и близкие изображения ДО назначения split."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a,b)] = min(a,b)

    users, pixels, files, buckets = {}, {}, {}, defaultdict(list)
    near_pairs = []
    duplicates = []
    for i, row in enumerate(rows):
        if row.get("user_id"):
            if row["user_id"] in users:
                union(i, users[row["user_id"]])
            users[row["user_id"]] = i
        if "pixel_sha256" not in row:
            continue
        for field, lookup in (("sha256", files), ("pixel_sha256", pixels)):
            value = row[field]
            if value in lookup:
                union(i, lookup[value])
                if field == "pixel_sha256":
                    duplicates.append({"source_id": row["source_id"], "canonical_source_id": rows[lookup[value]]["source_id"]})
                    row["exclusion"] = row.get("exclusion") or "exact_duplicate"
            else:
                lookup[value] = i
        dhash = int(row["dhash_64"], 16)
        for j in sorted(near_candidates(dhash, buckets, c["near_duplicate_hamming"])):
            if close_image(dhash, thumbs[i], int(rows[j]["dhash_64"],16), thumbs[j], c):
                union(i, j)
                near_pairs.append([rows[j]["source_id"], row["source_id"]])
        add_hash(i, dhash, buckets, c["near_duplicate_hamming"])
    members = defaultdict(list)
    for i in range(len(rows)):
        members[root(i)].append(i)
    for indices in members.values():
        group = "hagrid-group:" + hashlib.sha256("\n".join(sorted(rows[i]["source_id"] for i in indices)).encode()).hexdigest()[:24]
        position = int(stable_hash(group, c["seed"])[:16],16) / 16**16
        split = "train" if position < c["split_ratios"]["train"] else ("validation" if position < c["split_ratios"]["train"] + c["split_ratios"]["validation"] else "test")
        for i in indices:
            rows[i]["group_id"] = group
            rows[i]["split"] = "excluded" if rows[i].get("exclusion") else split
    return {"exact_duplicate_pairs": duplicates, "near_pairs_grouped": near_pairs,
            "groups": len(members), "largest_group": max(map(len,members.values()), default=0)}


def input_signature(c):
    source = ROOT / c["source_root"]
    inventory = [(str(p.relative_to(source)),p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(source.glob("*/*.jpg"))]
    return {"annotations_sha256": sha256_file(source / "annotations.json"),
            "inventory_sha256": hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
            "split_config": {k:c[k] for k in ("seed","split_ratios","near_duplicate_hamming","near_duplicate_rgb_mae","classes","class_to_id","additional_objects_policy")}}


def prepare(c):
    prepared = ROOT / c["prepared_dir"]
    signature = input_signature(c)
    if (prepared / "original.jsonl").exists():
        old = json.loads((prepared / "preparation_summary.json").read_text())
        if old["input_signature"] != signature:
            raise ValueError("Исходные файлы или правила split изменились; сохранённое разбиение не перезаписывается")
        print("Сохранённое разбиение оставлено без изменений", flush=True)
        return
    started = time.perf_counter()
    source = ROOT / c["source_root"]
    annotations = json.loads((source / "annotations.json").read_text())
    paths = sorted((p for p in source.glob("*/*.jpg") if p.parent.name in CLASSES), key=lambda p:(p.stem.endswith("-checkpoint"), str(p)))
    classes = list(CLASSES)
    jobs = []
    for path in paths:
        raw = annotations.get(path.parent.name, {}).get(path.stem)
        row = {"source_id": f"hagrid:{path.parent.name}/{path.stem}", "path": str(path.relative_to(ROOT)),
               "primary_class": path.parent.name, "labels": raw.get("labels",[]) if raw else [],
               "bboxes": raw.get("bboxes",[]) if raw else [], "user_id": raw.get("user_id") if raw else None}
        if not raw:
            row["exclusion"] = "missing_annotation"
        elif not valid_boxes(row["labels"],row["bboxes"],set(classes)|{"no_gesture"}):
            row["exclusion"] = "invalid_annotation"
        elif not row["user_id"]:
            row["exclusion"] = "missing_user_id"
        if not row.get("exclusion"):
            row = project_annotations(row)
        jobs.append((str(path), row))
    rows, thumbs = [], []
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for row, thumb in pool.map(scan_source, jobs, chunksize=16):
            rows.append(row)
            thumbs.append(thumb)
            if len(rows)%1000 == 0:
                print(f"Индексирование: {len(rows)}/{len(jobs)}", flush=True)
    thumbs = np.asarray(thumbs)
    grouping = group_sources(rows,thumbs,c)
    # Ручные изображения участвуют только в поиске совпадений, никогда в генерации.
    manual = []
    for path in sorted((ROOT / c["manual_root"]).glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        info, thumb = fingerprint(path)
        manual.append(dict(info,path=str(path.relative_to(ROOT)),thumb=thumb.tolist()))
    if len(manual) != 200:
        raise ValueError(f"Ожидались 200 ручных изображений, найдено {len(manual)}")
    manual_pixels = {r["pixel_sha256"] for r in manual}
    for row in rows:
        if row.get("pixel_sha256") in manual_pixels:
            row["exclusion"], row["split"] = "manual_exact_overlap", "excluded"
    prepared.mkdir(parents=True, exist_ok=True)
    np.save(prepared / "fingerprints.npy", thumbs, allow_pickle=False)
    write_jsonl(prepared / "manual_fingerprints.jsonl", manual)
    write_json(prepared / "preparation_summary.json", {
        "input_signature":signature, "raw_images":len(rows),
        "raw_annotated_images":sum(bool(r["labels"]) for r in rows),
        "raw_objects":sum(len(r["labels"]) for r in rows), "classes":classes,
        "split_images":dict(Counter(r["split"] for r in rows)),
        "exclusions":dict(Counter(r["exclusion"] for r in rows if r.get("exclusion"))),
        "grouping": grouping, "seconds":time.perf_counter()-started,
        "annotation_fields_omitted":c["excluded_annotation_fields"], "prepared_at_utc":datetime.now(timezone.utc).isoformat()})
    write_jsonl(prepared / "original.jsonl", rows)
    print("Разбиение сохранено: " + json.dumps(Counter(r["split"] for r in rows)), flush=True)


def affine_matrix(width, height, angle_degrees=0, scale=1, shift_x=0, shift_y=0):
    angle = math.radians(angle_degrees)
    rotate_scale = np.array([[scale*math.cos(angle), -scale*math.sin(angle),0],
                             [scale*math.sin(angle), scale*math.cos(angle),0], [0,0,1]],float)
    to_origin = np.array([[1,0,-width/2],[0,1,-height/2],[0,0,1]],float)
    to_center = np.array([[1,0,width/2+shift_x*width],[0,1,height/2+shift_y*height],[0,0,1]],float)
    return to_center @ rotate_scale @ to_origin


def transform_boxes(boxes, width, height, matrix):
    result = []
    for x,y,w,h in boxes:
        corners = np.array([[x*width,y*height,1],[(x+w)*width,y*height,1],
                            [(x+w)*width,(y+h)*height,1],[x*width,(y+h)*height,1]])
        changed = corners @ np.asarray(matrix).T
        low, high = changed[:,:2].min(axis=0), changed[:,:2].max(axis=0)
        # Не обрезаем рамки и не удаляем объекты. Отбрасывается весь кандидат.
        if (low < -1e-8).any() or (high > [width+1e-8,height+1e-8]).any() or (high-low <= 0).any():
            raise ValueError("object_outside_image")
        low = np.maximum(low,0)
        high = np.minimum(high,[width,height])
        result.append([float(low[0]/width),float(low[1]/height),float((high[0]-low[0])/width),float((high[1]-low[1])/height)])
    return result


def apply_transform(image, boxes, method, parameters):
    if method == "geometric":
        matrix = affine_matrix(image.width,image.height,**parameters)
        changed_boxes = transform_boxes(boxes,image.width,image.height,matrix)
        inverse = np.linalg.inv(matrix)[:2].ravel()
        color = tuple(int(x) for x in np.median(np.asarray(image)[[0,-1]][:,[0,-1]].reshape(-1,3),axis=0))
        changed = image.transform(image.size,Image.Transform.AFFINE,tuple(inverse),
                                  resample=Image.Resampling.BICUBIC,fillcolor=color)
        return changed, changed_boxes, matrix.tolist()
    if method != "photometric":
        raise ValueError("invalid_method")
    changed = ImageEnhance.Brightness(image).enhance(parameters["brightness"])
    changed = ImageEnhance.Contrast(changed).enhance(parameters["contrast"])
    changed = ImageEnhance.Color(changed).enhance(parameters["saturation"])
    return changed, [list(box) for box in boxes], np.eye(3).tolist()


def make_plan(rows, c):
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("Пустой train")
    if c["target_images"] < len(rows):
        raise ValueError("Целевой объём меньше исходного рабочего датасета")
    frozen_path = ROOT/c["prepared_dir"]/"synthetic_plan.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        plan = frozen["jobs"]
        if frozen["config_digest"] != config_digest(c):
            raise ValueError("Frozen synthetic plan configuration changed")
        if len(plan) != c["target_images"] or len({j["source_id"] for j in plan}) != len(plan):
            raise ValueError("Invalid frozen synthetic plan size/IDs")
        if not {j["parent_source_id"] for j in plan} <= {r["source_id"] for r in train}:
            raise ValueError("Frozen synthetic parent outside Train")
        return plan
    quotas = [round(c["target_images"]*c["geometric_share"])]
    quotas.append(c["target_images"]-quotas[0])
    # Один общий порядок и циклическое продолжение между методами: суммарная
    # нагрузка на источники отличается максимум на один вариант.
    ordered = sorted(train,key=lambda r:stable_hash(r["source_id"],c["seed"]))
    use = Counter()
    result, offset = [], 0
    for method,total in zip(METHODS,quotas):
        for ordinal in range(total):
            parent = ordered[(offset+ordinal)%len(ordered)]
            use[parent["source_id"]] += 1
            result.append({"source_id":f"synthetic:hagrid:{method}:{ordinal+1:06}",
                           "parent_source_id":parent["source_id"],"method":method,
                           "variant":use[parent["source_id"]]})
        offset += total
    return result


def parameters_for(job, c, attempt):
    rng = random.Random(int(stable_hash(f"{job['source_id']}:{attempt}",c["seed"]),16))
    params = {key:rng.uniform(*bounds) for key,bounds in c[job["method"]].items()}
    if job["method"] == "geometric":
        params["angle_degrees"] = params.pop("angle_degrees", params.pop("angle",0))
    return params


def encode_image(image, c):
    buffer = BytesIO()
    image.save(buffer,format="JPEG",quality=c["jpeg_quality"],subsampling=0,optimize=False)
    return buffer.getvalue()


def photometric_hand_quality(original, changed, boxes):
    """Консервативно ограничить потерю контраста и клиппинг внутри каждой руки."""
    for x,y,w,h in boxes:
        rect = (int(x*original.width),int(y*original.height),
                min(original.width,math.ceil((x+w)*original.width)),min(original.height,math.ceil((y+h)*original.height)))
        before = np.asarray(original.crop(rect).convert("L"),dtype=float)
        after = np.asarray(changed.crop(rect).convert("L"),dtype=float)
        if before.size == 0:
            return "empty_hand_patch"
        if before.std() > 5 and after.std() < .8*before.std():
            return "hand_contrast_loss"
        if np.mean((after <= 2)|(after >= 253)) > np.mean((before <= 2)|(before >= 253)) + .05:
            return "hand_clipping_increase"
    return None


def render_job(payload):
    job,parent,c,start_attempt = payload
    failures = Counter()
    with Image.open(ROOT / parent["path"]) as opened:
        opened.load()
        image = opened.convert("RGB")
    for attempt in range(start_attempt,c["max_attempts"]):
        params = parameters_for(job,c,attempt)
        if job["method"] == "photometric" and max(abs(v-1) for v in params.values()) < .04:
            failures["near_identity_parameters"] += 1
            continue
        try:
            transformed,boxes,matrix = apply_transform(image,parent["bboxes"],job["method"],params)
            background = parent.get("background_objects",[])
            background_boxes = [b["bbox"] for b in background]
            if background_boxes and job["method"] == "geometric":
                background_boxes = transform_boxes(background_boxes,image.width,image.height,matrix)
        except ValueError as error:
            failures[str(error)] += 1
            continue
        difference = np.abs(np.asarray(transformed,dtype=float)-np.asarray(image,dtype=float)).mean()
        if difference < 1:
            failures["insufficient_pixel_change"] += 1
            continue
        if job["method"] == "photometric" and difference > 20:
            failures["excessive_photometric_change"] += 1
            continue
        if job["method"] == "photometric":
            reason = photometric_hand_quality(image,transformed,parent["bboxes"])
            if reason:
                failures[reason] += 1
                continue
        payload_bytes = encode_image(transformed,c)
        # Хеш и визуальные проверки относятся к реально сохранённому JPEG.
        decoded = Image.open(BytesIO(payload_bytes)).convert("RGB")
        record = {"source_id":job["source_id"],"parent_source_id":parent["source_id"],
                  "path":f"{c['output_dir']}/images/{job['method']}/{job['source_id'].split(':')[-1]}.jpg",
                  "augmentation_method":job["method"], "is_synthetic":True,"split":"train",
                  "group_id":parent["group_id"],"user_id":parent["user_id"],
                  "width":decoded.width,"height":decoded.height,"labels":parent["labels"],"bboxes":boxes,
                  "parameters":params,"affine_matrix":matrix,"attempt":attempt,
                  "variant":job["variant"],"sha256":hashlib.sha256(payload_bytes).hexdigest(),
                  "pixel_sha256":pixel_hash(decoded),"bytes":len(payload_bytes),
                  "mean_absolute_pixel_change":float(difference)}
        if "background_objects" in parent:
            record["background_objects"] = [dict(b,bbox=box) for b,box in zip(background,background_boxes)]
            record["annotation_policy"] = "no_gesture_background"
        destination = ROOT / record["path"]
        destination.parent.mkdir(parents=True,exist_ok=True)
        tmp = destination.with_suffix(".tmp")
        tmp.write_bytes(payload_bytes)
        tmp.replace(destination)
        record["dhash_64"] = f"{image_dhash(destination):016x}"
        return record, small_rgb(decoded), dict(failures)
    raise ValueError(f"Исчерпаны попытки для {job['source_id']}: {dict(failures)}")


def holdout_index(rows,thumbs,c):
    result, buckets = [], defaultdict(list)
    for i,row in enumerate(rows):
        if row["split"] in ("validation","test"):
            index = len(result)
            result.append((row,thumbs[i]))
            add_hash(index,int(row["dhash_64"],16),buckets,c["near_duplicate_hamming"])
    return result,buckets


def near_holdout(record,thumb,index,buckets,c):
    value = int(record["dhash_64"],16)
    return [index[i][0]["source_id"] for i in sorted(near_candidates(value,buckets,c["near_duplicate_hamming"]))
            if close_image(value,thumb,int(index[i][0]["dhash_64"],16),index[i][1],c)]


def config_digest(c):
    return hashlib.sha256(json.dumps({k:v for k,v in c.items() if k not in ("workers","minimum_free_gib")},sort_keys=True).encode()).hexdigest()


def generate(c,limit=None):
    prepared,output = ROOT/c["prepared_dir"],ROOT/c["output_dir"]
    if input_signature(c) != json.loads((prepared/"preparation_summary.json").read_text())["input_signature"]:
        raise ValueError("Исходные файлы или правила разбиения изменились после подготовки")
    rows = read_jsonl(prepared/"original.jsonl")
    parents = {r["source_id"]:r for r in rows}
    thumbs = np.load(prepared/"fingerprints.npy",allow_pickle=False)
    manual = read_jsonl(prepared/"manual_fingerprints.jsonl")
    if any(sha256_file(ROOT/r["path"]) != r["sha256"] for r in manual):
        raise ValueError("Ручные изображения изменились после подготовки")
    index,buckets = holdout_index(rows,thumbs,c)
    plan = make_plan(rows,c)
    output.mkdir(parents=True,exist_ok=True)
    state_path = output/"generation_state.json"
    old_state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if old_state and old_state["config_digest"] != config_digest(c):
        raise ValueError("Параметры изменены: продолжение в тот же каталог запрещено")
    if old_state and (old_state["pillow"] != PILLOW_VERSION or old_state["numpy"] != np.__version__):
        raise ValueError("Для продолжения нужны сохранённые версии Pillow и NumPy")
    saved = read_jsonl(output/"annotations.jsonl",recover_tail=True)
    if len({r["source_id"] for r in saved}) != len(saved):
        raise ValueError("Дубли ID в сохранённом журнале")
    known_plan = {r["source_id"]:r for r in plan}
    for row in saved:
        if row["source_id"] not in known_plan or row["parent_source_id"] != known_plan[row["source_id"]]["parent_source_id"]:
            raise ValueError("Сохранённый результат отличается от плана")
        if not (ROOT/row["path"]).is_file() or sha256_file(ROOT/row["path"]) != row["sha256"]:
            raise ValueError(f"Повреждён сохранённый файл {row['path']}; сначала восстановите или исключите запись")
    saved_ids = {r["source_id"] for r in saved}
    pending = [job for job in plan if job["source_id"] not in saved_ids]
    if limit is not None:
        pending = pending[:limit]
    estimate = int(sum(r.get("bytes",0) for r in rows)/max(len(rows),1)*1.8*len(pending))
    free = shutil.disk_usage(output).free
    if free < estimate + c["minimum_free_gib"]*1024**3:
        raise OSError(f"Недостаточно места: свободно {free}, оценка {estimate} + резерв")
    file_hashes = {r["sha256"] for r in rows+manual+saved if "sha256" in r}
    pixels = {r["pixel_sha256"] for r in rows+manual+saved if "pixel_sha256" in r}
    state = dict(old_state or {"config_digest":config_digest(c),"created_at_utc":datetime.now(timezone.utc).isoformat(),
                              "generation_seconds":0,"rejections":{},"runs":[],"pillow":PILLOW_VERSION,"numpy":np.__version__})
    rejected = Counter(state["rejections"])
    started = time.perf_counter()
    accepted = 0
    write_json(state_path,state)
    try:
        with (output/"annotations.jsonl").open("a",encoding="utf-8") as ledger, ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            payloads = ((job,parents[job["parent_source_id"]],c,job.get("attempt",0)) for job in pending)
            for job,(record,thumb,failures) in zip(pending,pool.map(render_job,payloads,chunksize=4)):
                rejected.update(failures)
                while True:
                    reason = None
                    if record["sha256"] in file_hashes or record["pixel_sha256"] in pixels:
                        reason = "exact_duplicate_candidate"
                    elif near_holdout(record,thumb,index,buckets,c):
                        reason = "near_holdout_candidate"
                    if reason is None:
                        break
                    rejected[reason] += 1
                    record,thumb,failures = render_job((job,parents[job["parent_source_id"]],c,record["attempt"]+1))
                    rejected.update(failures)
                file_hashes.add(record["sha256"])
                pixels.add(record["pixel_sha256"])
                ledger.write(json.dumps(record,ensure_ascii=False)+"\n")
                ledger.flush()
                accepted += 1
                if accepted%250 == 0:
                    state.update(rejections=dict(rejected),saved_images=len(saved)+accepted)
                    write_json(state_path,state)
                    print(f"Генерация: {len(saved)+accepted}/{len(plan)}; отклонено {sum(rejected.values())}; {time.perf_counter()-started:.1f} с",flush=True)
    finally:
        elapsed = time.perf_counter()-started
        state["generation_seconds"] += elapsed
        state["rejections"] = dict(rejected)
        state["saved_images"] = len(saved)+accepted
        state["runs"].append({"finished_at_utc":datetime.now(timezone.utc).isoformat(),"accepted":accepted,"seconds":elapsed})
        write_json(state_path,state)
    print(json.dumps({"accepted":accepted,"total":len(saved)+accepted,"remaining":len(plan)-len(saved)-accepted}),flush=True)


def validate_record(row,parent,c,replay=False):
    required = {"source_id","parent_source_id","path","augmentation_method","is_synthetic","split","group_id","user_id","width","height","labels","bboxes","parameters","affine_matrix","attempt","sha256","pixel_sha256","bytes","variant","dhash_64"}
    errors = []
    if required-row.keys():
        return ["missing_fields"],None
    if parent is None or parent["split"] != "train" or not parent.get("user_id"):
        return ["parent_not_in_train"],None
    method = row["augmentation_method"]
    if method not in METHODS:
        return ["invalid_method"],None
    if row["labels"] != parent["labels"]:
        errors.append("labels_changed")
    if not valid_boxes(row["labels"],row["bboxes"],set(parent["labels"])):
        errors.append("invalid_boxes")
    if row["group_id"] != parent["group_id"] or row["user_id"] != parent["user_id"]:
        errors.append("group_or_user_changed")
    if row["is_synthetic"] is not True or row["split"] != "train":
        errors.append("invalid_provenance")
    if (row["width"],row["height"]) != (parent["width"],parent["height"]):
        errors.append("dimensions_changed")
    if any(field in row for field in c["excluded_annotation_fields"]):
        errors.append("stale_annotation_fields")
    try:
        if row["parameters"] != parameters_for({"source_id":row["source_id"],"method":method},c,row["attempt"]):
            errors.append("parameters_not_reproducible")
        matrix = affine_matrix(parent["width"],parent["height"],**row["parameters"]) if method == "geometric" else np.eye(3)
        expected = transform_boxes(parent["bboxes"],parent["width"],parent["height"],matrix) if method == "geometric" else parent["bboxes"]
        if not np.allclose(row["affine_matrix"],matrix,rtol=0,atol=1e-12) or not np.allclose(row["bboxes"],expected,rtol=0,atol=1e-12):
            errors.append("bbox_transform_mismatch")
        if method == "photometric" and row["bboxes"] != parent["bboxes"]:
            errors.append("photometric_boxes_changed")
        if "background_objects" in parent:
            background = parent["background_objects"]
            expected_background = [b["bbox"] for b in background]
            if expected_background and method == "geometric":
                expected_background = transform_boxes(expected_background,parent["width"],parent["height"],matrix)
            actual_background = row.get("background_objects",[])
            if ([b.get("label") for b in actual_background] != [b["label"] for b in background]
                or not np.allclose([b["bbox"] for b in actual_background],expected_background,rtol=0,atol=1e-12)):
                errors.append("background_metadata_changed")
        path = ROOT/row["path"]
        if path.resolve().parent.parent != (ROOT/c["output_dir"]/"images").resolve() or path.parent.name != method:
            errors.append("invalid_image_path")
        info,thumb = fingerprint(path)
        for field in ("sha256","pixel_sha256","dhash_64","width","height","bytes"):
            if info[field] != row[field]:
                errors.append(f"file_{field}_mismatch")
        if replay:
            with Image.open(ROOT/parent["path"]) as image:
                result,_,_ = apply_transform(image.convert("RGB"),parent["bboxes"],method,row["parameters"])
            if hashlib.sha256(encode_image(result,c)).hexdigest() != info["sha256"]:
                errors.append("pixel_replay_mismatch")
        return errors,thumb
    except (OSError,ValueError,TypeError,KeyError) as error:
        return errors+[f"unreadable_or_invalid:{error}"],None


def check_job(payload):
    row,parent,c,replay = payload
    errors,thumb = validate_record(row,parent,c,replay)
    return row["source_id"],errors,thumb


def check(c,replay=False,allow_incomplete=False):
    output,prepared = ROOT/c["output_dir"],ROOT/c["prepared_dir"]
    original = read_jsonl(prepared/"original.jsonl")
    parents = {r["source_id"]:r for r in original}
    rows = read_jsonl(output/"annotations.jsonl")
    manual = read_jsonl(prepared/"manual_fingerprints.jsonl")
    index,buckets = holdout_index(original,np.load(prepared/"fingerprints.npy",allow_pickle=False),c)
    errors = []
    def problem(reason,source_id=None):
        errors.append({"source_id":source_id,"reason":reason})
    for row in original:
        if row["primary_class"] not in CLASSES or (row["split"] != "excluded" and not valid_boxes(row["labels"],row["bboxes"],CLASSES)):
            problem("non_target_or_invalid_original_annotation",row["source_id"])
    for split in ("train","validation","test"):
        if {l for r in original if r["split"]==split for l in r["labels"]} != set(CLASSES):
            problem(f"missing_target_classes:{split}")
    if input_signature(c) != json.loads((prepared/"preparation_summary.json").read_text())["input_signature"]:
        problem("source_inventory_changed")
    groups = {s:{r["group_id"] for r in original if r["split"]==s} for s in ("train","validation","test")}
    users = {s:{r["user_id"] for r in original if r["split"]==s} for s in groups}
    for a,b in itertools.combinations(groups,2):
        if groups[a]&groups[b] or users[a]&users[b]:
            problem(f"split_group_leakage:{a}:{b}")
    planned = {r["source_id"]:r for r in make_plan(original,c)}
    ids,files,pixels = set(),{r["sha256"] for r in original+manual if "sha256" in r},{r["pixel_sha256"] for r in original+manual if "pixel_sha256" in r}
    for row in rows:
        sid = row.get("source_id")
        if sid in ids:
            problem("duplicate_id",sid)
        ids.add(sid)
        plan_row = planned.get(sid)
        if plan_row is None or plan_row["parent_source_id"] != row.get("parent_source_id") or plan_row["method"] != row.get("augmentation_method") or plan_row["variant"] != row.get("variant"):
            problem("plan_mismatch",sid)
        elif "attempt" in plan_row and row.get("attempt") != plan_row["attempt"]:
            problem("frozen_attempt_mismatch",sid)
        if row.get("sha256") in files or row.get("pixel_sha256") in pixels:
            problem("exact_duplicate",sid)
        files.add(row.get("sha256")); pixels.add(row.get("pixel_sha256"))
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        jobs = ((r,parents.get(r.get("parent_source_id")),c,replay) for r in rows)
        for i,(sid,issues,thumb) in enumerate(pool.map(check_job,jobs,chunksize=8),1):
            for issue in issues:
                problem(issue,sid)
            if thumb is not None and near_holdout(rows[i-1],thumb,index,buckets,c):
                problem("near_holdout",sid)
            if i%2000 == 0:
                print(f"Проверка: {i}/{len(rows)}",flush=True)
    if not allow_incomplete and ids != set(planned):
        problem(f"target_mismatch:{len(rows)}!={len(planned)}")
    image_files = list((output/"images").glob("*/*.jpg"))
    if {str(p.relative_to(ROOT)) for p in image_files} != {r.get("path") for r in rows}:
        problem("unregistered_or_missing_image_files")
    result = {"status":"PASSED" if not errors else "FAILED","images":len(rows),
              "replay_all_images":replay,"target_checked":not allow_incomplete,"errors":errors,
              "checked_at_utc":datetime.now(timezone.utc).isoformat(),
              "manifest_sha256":sha256_file(output/"annotations.jsonl")}
    write_json(output/"validation_summary.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def statistics(original,rows,c,state,prepared_summary):
    usable = [r for r in original if r["split"] != "excluded"]
    count_objects = lambda records: dict(sorted(Counter(label for r in records for label in r["labels"]).items()))
    train = [r for r in usable if r["split"]=="train"]
    base_counts = count_objects(train)
    distributions = {m:count_objects([r for r in rows if r["augmentation_method"]==m]) for m in METHODS}
    base_total = sum(base_counts.values())
    image_bytes = sum((ROOT/r["path"]).stat().st_size for r in rows)
    manifest = ROOT/c["output_dir"]/"annotations.jsonl"
    annotation_bytes = manifest.stat().st_size if manifest.exists() else 0
    deviations = {m:{label:100*(counts.get(label,0)/max(sum(counts.values()),1)-base_counts.get(label,0)/max(base_total,1)) for label in sorted(base_counts)} for m,counts in distributions.items()}
    return {"original_images":len(original),"original_objects":sum(len(r["labels"]) for r in original),
            "reused_images":state.get("reused_images",0),"new_images":state.get("new_images",len(rows)),
            "excluded_previous_images":state.get("excluded_previous_images",0),
            "original_background_objects":sum(len(r.get("background_objects",[])) for r in original),
            "synthetic_background_objects":sum(len(r.get("background_objects",[])) for r in rows),
            "usable_images":len(usable),"usable_objects":sum(len(r["labels"]) for r in usable),
            "split_images":dict(Counter(r["split"] for r in original)),
            "split_objects":{s:sum(len(r["labels"]) for r in usable if r["split"]==s) for s in ("train","validation","test")},
            "target_images":c["target_images"],"synthetic_images":len(rows),"synthetic_objects":sum(len(r["labels"]) for r in rows),
            "images_per_method":dict(Counter(r["augmentation_method"] for r in rows)),
            "objects_per_method":{m:sum(counts.values()) for m,counts in distributions.items()},
            "original_class_objects":count_objects(original),"train_class_objects":base_counts,
            "synthetic_class_objects":count_objects(rows),"method_class_objects":distributions,
            "class_share_deviation_percentage_points":deviations,
            "max_class_share_deviation_pp":{m:max(map(abs,values.values()),default=0) for m,values in deviations.items()},
            "unique_parents":len({r["parent_source_id"] for r in rows}),
            "max_derivatives_per_parent":max(Counter(r["parent_source_id"] for r in rows).values(),default=0),
            "unique_parents_per_method":{m:len({r["parent_source_id"] for r in rows if r["augmentation_method"]==m}) for m in METHODS},
            "rejected_candidates":sum(state.get("rejections",{}).values()),"rejection_reasons":state.get("rejections",{}),
            "duplicate_candidates":state.get("rejections",{}).get("exact_duplicate_candidate",0),
            "source_exclusions":prepared_summary["exclusions"],
            "source_file_duplicate_extras":len([r for r in original if "sha256" in r])-len({r["sha256"] for r in original if "sha256" in r}),
            "source_pixel_duplicate_extras":len([r for r in original if "pixel_sha256" in r])-len({r["pixel_sha256"] for r in original if "pixel_sha256" in r}),
            "generation_seconds":state.get("generation_seconds"),
            "synthetic_image_bytes":image_bytes,"annotation_bytes":annotation_bytes,
            "synthetic_dataset_bytes":image_bytes+annotation_bytes,
            "synthetic_to_original_ratio":len(rows)/max(len(original),1)}
