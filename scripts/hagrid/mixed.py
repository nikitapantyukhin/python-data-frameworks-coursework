"""Import, CPU proposals, explicit human review and a separate mixed HaGRID release.

No image generation. Historical archives, receipts, annotations and runs are read-only.
Run ``python -m scripts.hagrid.mixed --help`` for the staged workflow.

Counters describe the selected release, not all imported or generated candidates.
``accepted_generated`` counts generations accepted through human annotation review;
``pseudo_labeled`` counts generations with automatic YOLO annotations. A zero
``accepted_generated`` does not imply that the release has no generative images.
The composition is stored in ``actual_synthetic`` (``synthetic_methods`` in check output).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import shutil
import stat
import tarfile
import threading
from urllib.parse import urlparse, parse_qs
import zipfile

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

from scripts.common import ROOT, CLASSES, read, read_jsonl, require, sha256, write_json, write_jsonl
from scripts import experiments as ex
from scripts.hagrid import protocol as v2
from scripts.hagrid.augment import add_hash, near_candidates, close_image

VERSION = 'hagrid_v2_mixed'
PSEUDO_VERSION = 'hagrid_v2_mixed_pseudo'
PSEUDO_SELECTION = ROOT / '.local/repeats/hagrid_v2_pseudo_selection'
PSEUDO_DATA = ROOT / '.local/repeats/hagrid_v2_mixed_pseudo'
DEFAULT = ROOT / '.local/repeats/hagrid_v2_mixed'
WORK = ROOT / '.local/repeats/hagrid_v2_import_all'
SEED = 20261213
REVIEW_FLAGS = ('gesture_valid', 'anatomy_valid', 'all_hands_reviewed', 'bbox_reviewed', 'artifacts_checked')


def now():
    return datetime.now(timezone.utc).isoformat()


def local_path(path):
    path = Path(path).resolve()
    require(path.is_relative_to((ROOT / '.local/repeats').resolve()), 'Use .local/repeats for new outputs')
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def canonical_pool(base=v2.DEFAULT):
    """Rebase the complete historical conventional pool, never its files."""
    canonical = read_jsonl(Path(base) / 'catalog.jsonl')
    parents = {r['source_id']: r for r in canonical if r['source'] == 'original'}
    pool = []
    for saved in read_jsonl(ROOT / v2.configuration()['catalog']):
        if saved['source'] != 'synthetic':
            continue
        row = deepcopy(saved)
        parent = parents[row['parent_source_id']]
        require(parent['source'] == 'original' and parent['split'] == row['split'] == 'train', 'Invalid conventional parent')
        row['historical_identity'] = {k: row.get(k) for k in ('group_id', 'cv_group_id', 'user_id')}
        row.update({k: parent.get(k) for k in ('group_id', 'cv_group_id', 'user_id')})
        row['pixel_hash_space'] = v2.configuration()['pixel_hash_space']
        pool.append(row)
    return canonical, pool


def safe_unzip(archive, destination):
    """No extractall, links, traversal, encrypted entries or decompression bombs."""
    destination = Path(destination)
    require(not destination.exists(), 'Extraction destination already exists')
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        require(len(entries) <= 30000 and sum(i.file_size for i in entries) <= 8 * 1024**3, 'Archive exceeds limits')
        seen = set()
        for item in entries:
            name = PurePosixPath(item.filename)
            # ZipInfo normalizes Windows separators; validate the original member too.
            require(item.orig_filename == item.filename and item.filename and
                    '\\' not in item.filename and ':' not in item.filename and
                    not name.is_absolute() and '..' not in name.parts and
                    not stat.S_ISLNK(item.external_attr >> 16) and not item.flag_bits & 1,
                    'Unsafe ZIP member: ' + item.filename)
            key = str(name).casefold()
            require(key not in seen and item.file_size <= 64 * 1024**2, 'Duplicate/oversized ZIP member')
            seen.add(key)
        destination.mkdir(parents=True)
        for item in entries:
            target = destination.joinpath(*PurePosixPath(item.filename).parts)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as source, target.open('xb') as out:
                    shutil.copyfileobj(source, out)  # reads to EOF, including CRC validation


def fingerprint(row):
    pixels, dhash, thumb = v2.inspect_image(row)
    row.update(pixel_sha256=pixels, dhash_64=dhash,
               pixel_hash_space='RGB_after_EXIF_transpose_with_dimensions')
    return thumb


def import_archives(archives, output=WORK, base=v2.DEFAULT, prior_work=None):
    output = local_path(output)
    require(not output.exists(), 'Import is immutable; choose a fresh --work')
    v2.check(base, verify_images=False)
    canonical, pool = canonical_pool(base)
    plan = read(Path(base) / 'plan.json')
    by = {r['source_id']: r for r in canonical}
    folds = {sid: s['fold'] for s in plan['cv'] for sid in s['evaluation']}
    config = v2.configuration()
    output.mkdir(parents=True)
    rows, archives_report, bad, thumbs = [], [], [], {}
    if prior_work:
        prior_work = Path(prior_work)
        rows = checked_import(prior_work)
        old = read(prior_work / 'import_report.json')
        archives_report = old['archives']
        require(old['registry_sha256'] == plan['group_registry_sha256'], 'Different prior import registry')
        for row in rows:
            if row['annotation_status'] != 'quarantined':
                # Re-evaluate duplicates jointly; main checkpoint remains first.
                row['annotation_status'] = 'pending_human_review'
                thumbs[row['source_id']] = fingerprint(row)
    for archive in sorted(map(Path, archives), key=lambda p: str(p)):
        before = sha256(archive)
        dest = output / 'extracted' / before
        safe_unzip(archive, dest)
        receipts = {}
        for p in sorted(dest.rglob('*.json')):
            payload = read(p)
            if isinstance(payload, dict) and (payload.get('parent_source_id') or
                    payload.get('source_job', {}).get('parent_source_id') or
                    payload.get('source_ref', {}).get('parent_source_id')):
                key = payload.get('candidate_id', payload.get('id', p.stem))
                require(key not in receipts, 'Duplicate receipt candidate ID')
                receipts[key] = (p, payload)
        images = sorted(p for p in dest.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp') and 'images' in p.relative_to(dest).parts)
        matched = set()
        for p in images:
            row = {'source_id': 'synthetic:hagrid:import:' + before[:16] + ':' + p.stem,
                   'candidate_id': p.stem, 'path': relative(p), 'sha256': sha256(p),
                   'archive_sha256': before, 'annotation_status': 'pending_human_review',
                   'source': 'synthetic', 'method': 'generative', 'augmentation_method': 'generative',
                   'is_synthetic': True, 'split': 'train', 'checks': [], 'bboxes': [], 'labels': []}
            try:
                require(p.stem in receipts, 'Missing per-image receipt')
                receipt_path, receipt = receipts[p.stem]
                source_ref = receipt.get('source_ref', receipt.get('source_job', receipt))
                matched.add(p.stem)
                row.update(receipt_path=relative(receipt_path), receipt_sha256=sha256(receipt_path),
                           historical_receipt=receipt, parent_source_id=source_ref['parent_source_id'],
                           label=receipt.get('expected_class', receipt.get('class', receipt.get('label'))))
                require(row['label'] in CLASSES, 'Unknown expected class')
                parent = by[row['parent_source_id']]
                require(parent['source'] == 'original' and parent['split'] == 'train', 'Parent is not Original Train')
                require(parent['label'] == row['label'], 'Parent class mismatch')
                declared = receipt.get('image_sha256', receipt.get('sha256'))
                require(declared is not None and declared == row['sha256'], 'Missing/mismatching output checksum')
                for source in (receipt, source_ref):
                    for key in ('source_sha256', 'parent_sha256'):
                        if key in source:
                            require(source[key] == parent['sha256'], 'Parent checksum mismatch')
                with Image.open(p) as image:
                    image.verify()
                with Image.open(p) as image:
                    row['width'], row['height'] = ImageOps.exif_transpose(image).size
                row.update({k: parent.get(k) for k in ('group_id', 'cv_group_id', 'user_id')})
                row.update(source_sha256=parent['sha256'], parent_cv_validation_fold=folds[parent['source_id']],
                           group_registry_sha256=plan['group_registry_sha256'],
                           annotation_coordinate_space='exif_transposed_image')
                # Only reported fields. No invented model revision, control hash or software version.
                fields = ('model', 'model_revision', 'seed', 'prompt', 'negative_prompt', 'tag', 'steps',
                          'guidance_scale', 'conditioning', 'scheduler', 'generation_seconds', 'pose_file',
                          'strength', 'variant', 'source_transform', 'environment', 'masked', 'plan_sha256')
                row['generation'] = {k: receipt[k] for k in fields if k in receipt}
                row['generation_missing'] = [k for k in ('model', 'model_revision', 'control_sha256', 'software_versions') if k not in receipt]
                row['historical_cv'] = {k: source_ref.get(k) for k in ('group_id', 'cv_group_id', 'user_id', 'fold', 'split', 'parent_cv_validation_fold')}
                row['checks'] = ['image_decoded', 'output_checksum_matches_receipt', 'canonical_parent_train',
                                 'canonical_class_matches', 'canonical_groups_and_fold_rebased']
                thumbs[row['source_id']] = fingerprint(row)
            except (ValueError, KeyError, OSError, SyntaxError) as error:
                row.update(annotation_status='quarantined', import_error=str(error))
                bad.append({'path': row['path'], 'error': str(error)})
            rows.append(row)
        require(sha256(archive) == before, 'Input archive changed')
        archives_report.append({'path': relative(archive), 'sha256': before, 'images': len(images),
                                'receipts': len(receipts), 'unmatched_receipts': sorted(set(receipts) - matched),
                                'extracted': relative(dest), 'crc_checked': True})
    # Compare against every historical image, not just v2's 1000-image preview.
    reference = [r for r in canonical if r['source'] != 'synthetic'] + pool
    buckets, seen_file, seen_pixel, indexed, duplicates, near_pairs = defaultdict(list), {}, {}, [], [], []
    def index(row, thumb):
        n = len(indexed)
        indexed.append(row)
        thumbs[row['source_id']] = thumb
        seen_file[row['sha256']] = row['source_id']
        seen_pixel[row['pixel_sha256']] = row['source_id']
        add_hash(n, int(row['dhash_64'], 16), buckets, config['near_duplicate_hamming'])
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, (row, thumb) in enumerate(zip(reference, executor.map(fingerprint, reference)), 1):
            index(row, thumb)
            if i % 1000 == 0:
                print('Reference fingerprints:', i, flush=True)
    for row in rows:
        if row['annotation_status'] == 'quarantined':
            continue
        duplicate = seen_file.get(row['sha256']) or seen_pixel.get(row['pixel_sha256'])
        matches = []
        h = int(row['dhash_64'], 16)
        for j in sorted(near_candidates(h, buckets, config['near_duplicate_hamming'])):
            other = indexed[j]
            if close_image(h, thumbs[row['source_id']], int(other['dhash_64'], 16), thumbs[other['source_id']], config):
                matches.append(other['source_id'])
        if duplicate or matches:
            row.update(annotation_status='excluded_duplicate', duplicate_of=duplicate,
                       near_duplicate_of=matches)
            duplicates.append(row['source_id'])
            near_pairs.extend({'members': [s, row['source_id']]} for s in matches)
        else:
            index(row, thumbs[row['source_id']])
    write_jsonl(output / 'candidates.jsonl', rows)
    report = {'created_at': now(), 'training_ready': False, 'archives': archives_report,
              'candidates': len(rows), 'unique_parents': len({r.get('parent_source_id') for r in rows} - {None}),
              'by_class': dict(Counter(r.get('label', 'unknown') for r in rows)),
              'status': dict(Counter(r['annotation_status'] for r in rows)), 'errors': bad,
              'duplicate_ids': duplicates, 'near_pairs': near_pairs,
              'eligible_by_class': dict(Counter(r['label'] for r in rows if r['annotation_status'] == 'pending_human_review')),
              'registry_sha256': plan['group_registry_sha256'], 'base': relative(base),
              'base_catalog_sha256': sha256(Path(base) / 'catalog.jsonl'),
              'candidates_sha256': sha256(output / 'candidates.jsonl'),
              'review_required': 'Every eligible image: gesture, anatomy, all hands, artifacts, output BBoxes',
              'generation': 'Imported receipt facts only; missing fields remain unknown'}
    write_json(output / 'import_report.json', report)
    return report


def checked_import(work):
    work = Path(work)
    report = read(work / 'import_report.json')
    require(sha256(work / 'candidates.jsonl') == report['candidates_sha256'], 'Changed import manifest')
    require(sha256(ROOT / report['base'] / 'catalog.jsonl') == report['base_catalog_sha256'], 'Changed canonical catalog')
    for item in report['archives']:
        require(sha256(ROOT / item['path']) == item['sha256'], 'Changed original archive')
    rows = read_jsonl(work / 'candidates.jsonl')
    for row in rows:
        require(sha256(ROOT / row['path']) == row['sha256'], 'Changed candidate image')
        if row.get('receipt_path'):
            require(sha256(ROOT / row['receipt_path']) == row['receipt_sha256'], 'Changed original receipt')
    return rows


def infer(work=WORK, checkpoint=None, threads=4):
    """Only preliminary labels. CPU; no original BBox propagation."""
    from scripts import training
    import torch
    from ultralytics import YOLO
    work = Path(work)
    rows = checked_import(work)
    checkpoint = Path(checkpoint)
    require(checkpoint.is_file(), 'Supply existing historical A_final checkpoint')
    receipt = {'checkpoint': relative(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
               'device': 'cpu', 'threads': threads, 'imgsz': 320, 'conf': .05,
               'created_at': now(), 'annotation_status': 'automatic_unconfirmed',
               'import_sha256': sha256(work / 'candidates.jsonl')}
    saved = work / 'proposals.jsonl'
    proposals = read_jsonl(saved) if saved.exists() else []
    if proposals:
        old = read(work / 'inference.json')
        require(all(old[k] == receipt[k] for k in ('checkpoint_sha256', 'import_sha256', 'imgsz', 'conf')), 'Different inference inputs')
    done = {r['source_id'] for r in proposals}
    write_json(work / 'inference.json', receipt)
    torch.set_num_threads(threads)
    with training.offline_weights():
        model = YOLO(str(checkpoint))
        require([model.names[i] for i in range(len(CLASSES))] == list(CLASSES), 'Checkpoint class order differs')
        for i, row in enumerate(rows, 1):
            if row['annotation_status'] != 'pending_human_review' or row['source_id'] in done:
                continue
            result = model.predict(str(ROOT / row['path']), device='cpu', imgsz=320, conf=.05,
                                   iou=.7, max_det=20, verbose=False, save=False)[0]
            boxes = result.boxes.xyxyn.cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()
            confidence = result.boxes.conf.cpu().tolist()
            valid, labels, normalized = [], [], []
            for b, c in zip(boxes, classes):
                x1, y1, x2, y2 = b
                candidate = [x1, y1, x2 - x1, y2 - y1]
                try:
                    ex.xywh_to_yolo(candidate)
                    valid.append(True); labels.append(CLASSES[c]); normalized.append(candidate)
                except ValueError:
                    valid.append(False)
            flags = []
            if not boxes: flags.append('no_detection')
            if any(not v for v in valid): flags.append('invalid_geometry')
            if row['label'] not in labels: flags.append('expected_class_not_detected')
            if any(c != row['label'] for c in labels): flags.append('class_disagreement')
            if len(boxes) != 1: flags.append('check_all_hands')
            if not confidence or max(confidence) < .5: flags.append('low_confidence')
            proposal = {'source_id': row['source_id'], 'image_sha256': row['sha256'],
                        'expected_class': row['label'], 'parent_source_id': row['parent_source_id'],
                        'predicted_classes': [CLASSES[c] for c in classes], 'xyxyn': boxes,
                        'confidence': confidence, 'labels': labels, 'bboxes': normalized,
                        'flags': flags, 'priority': len(flags) * 10 + (1 - max(confidence, default=0)),
                        'annotation_status': 'automatic_unconfirmed',
                        'checkpoint_sha256': receipt['checkpoint_sha256']}
            with saved.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(proposal, ensure_ascii=False) + '\n')
            proposals.append(proposal)
            if i % 25 == 0:
                print('CPU proposals:', i, '/', len(rows), flush=True)
    require(sha256(checkpoint) == receipt['checkpoint_sha256'], 'Inference changed checkpoint')
    receipt.update(completed_at=now(), candidates=len(proposals), flags=dict(Counter(f for r in proposals for f in r['flags'])))
    write_json(work / 'inference.json', receipt)
    return receipt


def decisions(work):
    path = Path(work) / 'reviews.jsonl'
    return {r['source_id']: r for r in read_jsonl(path)} if path.exists() else {}


def validate_review(row, review):
    require(review['status'] in ('accepted', 'rejected'), 'Explicit decision required')
    require(review.get('image_sha256') == row['sha256'] and review.get('reviewer', '').strip(), 'Review image/reviewer missing')
    require(review.get('review_kind') == 'human_visual', 'Human visual review required')
    require(datetime.fromisoformat(review['reviewed_at']).tzinfo is not None, 'Review requires timezone')
    if review['status'] == 'accepted':
        require(all(review.get(k) is True for k in REVIEW_FLAGS), 'Confirm every visual quality check')
        require(review['labels'] and len(review['labels']) == len(review['bboxes']), 'Review all output BBoxes')
        require(all(c in CLASSES for c in review['labels']) and row['label'] in review['labels'], 'Wrong gesture; reject or correct output labels')
        for box in review['bboxes']:
            ex.xywh_to_yolo(box)
    return True


def pseudo_qc(row, proposal, threshold):
    """Strict image-level screen: keep every detection, or reject the photograph."""
    reasons = []
    require(.05 <= threshold <= 1, 'Invalid pseudo confidence threshold')
    if not proposal:
        return ['missing_proposal']
    if proposal.get('image_sha256') != row['sha256']: reasons.append('image_hash_mismatch')
    if proposal.get('expected_class') != row['label'] or proposal.get('parent_source_id') != row['parent_source_id']:
        reasons.append('expected_class_or_parent_mismatch')
    boxes, labels, conf = proposal.get('bboxes', []), proposal.get('labels', []), proposal.get('confidence', [])
    raw, predicted = proposal.get('xyxyn', []), proposal.get('predicted_classes', [])
    if not raw: reasons.append('no_detection')
    if not (len(raw) == len(boxes) == len(labels) == len(conf) == len(predicted)):
        reasons.append('invalid_geometry_or_detection_alignment')
    else:
        for box, xyxy, label, predicted_class, score in zip(boxes, raw, labels, predicted, conf):
            try:
                ex.xywh_to_yolo(box)
                require(len(xyxy) == 4 and np.isfinite(xyxy).all(), 'Invalid raw coordinates')
                x, y, w, h = box
                require(np.allclose([x, y, x + w, y + h], xyxy, atol=1e-8, rtol=0), 'Changed proposal geometry')
            except (ValueError, TypeError): reasons.append('invalid_geometry')
            if label != row['label'] or predicted_class != row['label']: reasons.append('class_disagreement')
            if not isinstance(score, (float, int)) or not np.isfinite(score) or not threshold <= score <= 1:
                reasons.append('low_or_invalid_confidence')
    return sorted(set(reasons))


def visual_decisions(selection):
    path = Path(selection) / 'visual_decisions.jsonl'
    result = {}
    for saved in read_jsonl(path) if path.exists() else []:
        row = dict(saved); previous = result.get(row['source_id'], {})
        # Replay actions, never stale client/process snapshots. Marking a page
        # viewed cannot undo an exclusion recorded concurrently by another actor.
        require(row['action'] in ('exclude', 'retain', 'viewed'), 'Invalid visual journal action')
        row['excluded'] = True if row['action'] == 'exclude' else False if row['action'] == 'retain' else previous.get('excluded', False)
        row['exclusion_reason'] = row.get('notes', '') if row['action'] == 'exclude' else '' if row['action'] == 'retain' else previous.get('exclusion_reason', '')
        row['excluded_by'] = row['reviewer'] if row['action'] == 'exclude' else None if row['action'] == 'retain' else previous.get('excluded_by')
        kind = row.get('reviewer_kind', 'human' if row['visually_reviewed'] else 'operator_id_list')
        row['reviewer_kind'] = kind
        for field, role in [('human_visual_reviewed', 'human'), ('assistant_visual_reviewed', 'assistant')]:
            row[field] = previous.get(field, False) or (row['visually_reviewed'] and kind == role)
        result[row['source_id']] = row
    return result


def pseudo_prepare(work=WORK, selection=PSEUDO_SELECTION, threshold=.5):
    selection, work = local_path(selection), Path(work)
    require(not selection.exists(), 'Choose a new immutable pseudo screening directory')
    rows = checked_import(work)
    inference = read(work / 'inference.json')
    proposals = read_jsonl(work / 'proposals.jsonl')
    require(inference['import_sha256'] == sha256(work / 'candidates.jsonl'), 'Changed inference import')
    require(len(proposals) == len({p['source_id'] for p in proposals}), 'Duplicate proposals')
    by = {p['source_id']: p for p in proposals}
    eligible = [r for r in rows if r['annotation_status'] == 'pending_human_review']
    require(set(by) == {r['source_id'] for r in eligible}, 'Missing/extra CPU proposals')
    screens, kept = [], []
    for row in eligible:
        proposal = by[row['source_id']]
        require(proposal['checkpoint_sha256'] == inference['checkpoint_sha256'], 'Different proposal model')
        reasons = pseudo_qc(row, proposal, threshold)
        screens.append({'source_id': row['source_id'], 'candidate_id': row['candidate_id'],
                        'label': row['label'], 'passed': not reasons, 'reasons': reasons,
                        'proposal_sha256': v2.digest(proposal)})
        if not reasons: kept.append(dict(source_id=row['source_id'], proposal=proposal))
    kept.sort(key=lambda r: (r['proposal']['expected_class'], r['source_id']))
    selection.mkdir(parents=True)
    write_jsonl(selection / 'screening.jsonl', screens)
    write_jsonl(selection / 'selected.jsonl', kept)
    write_jsonl(selection / 'visual_decisions.jsonl', [])
    inputs = {relative(work / p): sha256(work / p) for p in ('candidates.jsonl', 'import_report.json', 'proposals.jsonl', 'inference.json')}
    report = {'created_at': now(), 'annotation_mode': 'pseudo', 'threshold': threshold,
              'policy': 'all_detected_boxes_valid; all_confidences_at_least_threshold; all_classes_match_expected; no_box_dropping',
              'work': relative(work), 'input_sha256': inputs, 'screened': len(eligible), 'selected': len(kept),
              'by_class': dict(Counter(r['proposal']['expected_class'] for r in kept)),
              'rejected_reasons': dict(Counter(reason for r in screens for reason in r['reasons'])),
              'checkpoint_sha256': inference['checkpoint_sha256'],
              'screening_sha256': sha256(selection / 'screening.jsonl'), 'selected_sha256': sha256(selection / 'selected.jsonl'),
              'human_bbox_annotation': False, 'visual_review_required_for_training': False,
              'authorization': 'user_requested_explicit_automatic_pseudolabel_mode_and_nearest_available_class_balance'}
    write_json(selection / 'selection.json', report)
    make_contacts(selection)
    return report


def checked_selection(selection):
    selection = Path(selection)
    report = read(selection / 'selection.json')
    require(report['annotation_mode'] == 'pseudo' and all(sha256(ROOT / p) == h for p, h in report['input_sha256'].items()), 'Changed pseudo inputs')
    require(sha256(selection / 'selected.jsonl') == report['selected_sha256'] and
            sha256(selection / 'screening.jsonl') == report['screening_sha256'], 'Changed pseudo screen')
    rows = {r['source_id']: r for r in read_jsonl(ROOT / report['work'] / 'candidates.jsonl')}
    proposals = {p['source_id']: p for p in read_jsonl(ROOT / report['work'] / 'proposals.jsonl')}
    expected = {sid for sid, row in rows.items() if row['annotation_status'] == 'pending_human_review' and
                not pseudo_qc(row, proposals.get(sid), report['threshold'])}
    selected = read_jsonl(selection / 'selected.jsonl')
    require(len(selected) == len(expected) and {r['source_id'] for r in selected} == expected, 'Pseudo selection does not reproduce')
    for item in selected:
        require(item['proposal'] == proposals[item['source_id']], 'Pseudo annotations changed')
    return report, rows, selected


def make_contacts(selection):
    """Actual images, exact YOLO overlays and enlarged hand crops; no generated visuals."""
    selection = Path(selection)
    _, rows, selected = checked_selection(selection)
    destination = selection / 'contacts'; destination.mkdir(exist_ok=True)
    try: font = ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError: font = ImageFont.load_default(size=17)
    cards, index = [], []
    for number, item in enumerate(selected, 1):
        row, proposal = rows[item['source_id']], item['proposal']
        with Image.open(ROOT / row['path']) as opened: image = ImageOps.exif_transpose(opened).convert('RGB')
        overlay = image.copy(); draw = ImageDraw.Draw(overlay)
        for label, box, confidence in zip(proposal['labels'], proposal['bboxes'], proposal['confidence']):
            x, y, w, h = box; rect = (x * image.width, y * image.height, (x + w) * image.width, (y + h) * image.height)
            draw.rectangle(rect, outline='#00ff70', width=max(2, image.width // 200))
            draw.text((rect[0], max(0, rect[1] - 22)), f'{label} {confidence:.3f}', fill='#00ff70', font=font, stroke_width=1, stroke_fill='black')
        overlay.save(destination / f'{number:03d}_overlay.jpg', quality=94)
        card = Image.new('RGB', (560, 410), '#202630'); ink = ImageDraw.Draw(card)
        ink.text((8, 5), f'{number:03d} | {row["candidate_id"]}', fill='white', font=font)
        ink.text((8, 29), f'{row["label"]} | conf {min(proposal["confidence"]):.3f} | AUTO / PSEUDO', fill='#00ff70', font=font)
        overview = ImageOps.contain(overlay, (340, 340)); card.paste(overview, (5, 65))
        for j, box in enumerate(proposal['bboxes'][:2]):
            x, y, w, h = box; pad = .15 * max(w, h)
            crop = image.crop((max(0, int((x-pad)*image.width)), max(0, int((y-pad)*image.height)),
                               min(image.width, int((x+w+pad)*image.width)+1), min(image.height, int((y+h+pad)*image.height)+1)))
            crop = ImageOps.contain(crop, (200, 160)); card.paste(crop, (355, 65 + j*170))
        card.save(destination / f'{number:03d}_card.jpg', quality=92)
        cards.append(card)
        index.append({'number': number, 'source_id': row['source_id'], 'candidate_id': row['candidate_id'], 'label': row['label'],
                      'card': f'{number:03d}_card.jpg', 'overlay': f'{number:03d}_overlay.jpg'})
    for start in range(0, len(cards), 12):
        sheet = Image.new('RGB', (560*3, 410*4), '#10151c')
        for j, card in enumerate(cards[start:start+12]): sheet.paste(card, ((j % 3)*560, (j//3)*410))
        sheet.save(destination / f'sheet_{start//12+1:02d}.jpg', quality=94)
    write_json(selection / 'contacts.json', index)


def append_visual(selection, identifiers, action, reviewer, visually_reviewed=False, reviewer_kind=None, notes=''):
    require(action in ('exclude', 'retain', 'viewed') and reviewer.strip(), 'Explicit action/reviewer required')
    selection = Path(selection)
    index = read(selection / 'contacts.json')
    resolved = set()
    for value in map(str, identifiers):
        found = [r for r in index if value in (r['source_id'], r['candidate_id'], str(r['number']), f'{r["number"]:03d}')]
        require(len(found) == 1, 'Unknown or ambiguous candidate ID: ' + value)
        resolved.add(found[0]['source_id'])
    existing = visual_decisions(selection)
    with (selection / 'visual_decisions.jsonl').open('a', encoding='utf-8') as stream:
        for sid in sorted(resolved):
            previous = existing.get(sid, {})
            excluded = action == 'exclude' or (action == 'viewed' and previous.get('excluded', False))
            row = {'source_id': sid, 'action': action, 'excluded': excluded,
                   'visually_reviewed': visually_reviewed or previous.get('visually_reviewed', False),
                   'reviewer': reviewer.strip(), 'recorded_at': now(),
                   'reviewer_kind': reviewer_kind or ('human' if visually_reviewed else 'operator_id_list'),
                   'notes': notes,
                   'review_scope': 'image_visual_screen_only; bounding_boxes_remain_automatic'}
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    return {'saved': len(resolved), 'action': action}


def pseudo_generated(selection, snapshot=None):
    report, rows, selected = checked_selection(selection)
    visual = visual_decisions(selection) if snapshot is None else {r['source_id']: r for r in snapshot}
    require(set(visual) <= {r['source_id'] for r in selected}, 'Visual decision refers to an unselected candidate')
    for decision in visual.values():
        require(type(decision['excluded']) is bool and type(decision['visually_reviewed']) is bool and
                decision['reviewer'].strip() and datetime.fromisoformat(decision['recorded_at']).tzinfo is not None,
                'Malformed visual decision')
    generated = []
    for item in selected:
        row = rows[item['source_id']]
        decision = visual.get(row['source_id'])
        if decision and decision['excluded']: continue
        row = deepcopy(row); proposal = item['proposal']
        row.update(annotation_status='pseudo_labeled', labels=proposal['labels'], bboxes=proposal['bboxes'],
                   confidence=proposal['confidence'], visual_review=decision or {'visually_reviewed': False, 'status': 'not_reviewed'})
        row['annotation_provenance'] = {'kind': 'automatic_yolo_pseudolabel', 'human_bbox_annotation': False,
            'checkpoint_sha256': report['checkpoint_sha256'], 'threshold': report['threshold'],
            'proposal_sha256': v2.digest(proposal), 'selection_sha256': sha256(Path(selection) / 'selection.json')}
        row['yolo_boxes'] = [[CLASSES.index(c), *ex.xywh_to_yolo(b)] for c, b in zip(row['labels'], row['bboxes'])]
        generated.append(row)
    return generated


def nearest_class_targets(pool, generated, size=4000, seed=SEED):
    """Fill deficits over the most underrepresented available classes, independent of Test."""
    capacities = Counter(r['label'] for r in pool + generated)
    require(sum(capacities.values()) >= size, 'Insufficient existing synthetic pool')
    targets = {c: min(size // len(CLASSES), capacities[c]) for c in CLASSES}
    while sum(targets.values()) < size:
        available = [c for c in CLASSES if targets[c] < capacities[c]]
        label = min(available, key=lambda c: (targets[c], v2.digest([seed, c])))
        targets[label] += 1
    require(all(sum(r['label'] == c for r in generated) <= targets[c] for c in CLASSES), 'Too many pseudo images for target')
    return targets


def control_rows(rows, size=200, seed=SEED):
    """50 per class, with proportional method quotas and deterministic remainders."""
    require(size % len(CLASSES) == 0, 'Control must be class-balanced')
    chosen = []
    for label in CLASSES:
        cells = {m: [r for r in rows if r['label'] == label and r['method'] == m] for m in v2.METHODS}
        n = size // len(CLASSES)
        total = sum(map(len, cells.values()))
        require(total >= n, 'Insufficient class-balanced E quota: ' + label)
        quotas = {m: n * len(cell) // total for m, cell in cells.items()}
        order = sorted(cells, key=lambda m: (-(n * len(cells[m]) % total), v2.digest([seed, label, m])))
        for m in order[:n - sum(quotas.values())]: quotas[m] += 1
        for m, cell in cells.items():
            chosen.extend(sorted(cell, key=lambda r: v2.digest([seed, r['source_id']]))[:quotas[m]])
    return sorted(chosen, key=lambda r: r['source_id'])


def scopes_for(catalog, base_plan):
    by = {r['source_id']: r for r in catalog}
    pseudo_mode = any(r.get('annotation_status') == 'pseudo_labeled' for r in catalog)
    def scope(old):
        a = old['variants']['A']
        parents = set(a)
        groups = {by[s]['cv_group_id'] for s in old['evaluation'] + old['excluded_holdout']}
        manual = sorted((r for r in catalog if r['source'] == 'manual' and r['cv_group_id'] not in groups), key=lambda r: r['source_id'])
        syn = sorted((r for r in catalog if r['source'] == 'synthetic' and r['parent_source_id'] in parents and r['cv_group_id'] not in groups), key=lambda r: r['source_id'])
        conventional_cv = pseudo_mode and old.get('fold') is not None
        if conventional_cv: syn = [r for r in syn if r['method'] in v2.METHODS[:2]]
        require(len(manual) == 200, 'Mixed control requires the canonical 200 Manual images')
        control = control_rows(syn, 200, old['seed'])
        value = {k: deepcopy(old[k]) for k in ('seed', 'evaluation', 'excluded_holdout', 'validation', 'fold') if k in old}
        parts = ex.variants([by[s] for s in a], manual, syn, control)
        value.update(protocol_version=VERSION,
                     variants={k: [r['source_id'] for r in v] for k, v in parts.items()},
                     statistics={k: ex.statistics(v) for k, v in parts.items()},
                     evaluation_statistics=ex.statistics([by[s] for s in old['evaluation']]))
        if conventional_cv: value['pseudo_label_policy'] = 'conventional_only_teacher_independent_CV'
        value['audit'] = audit_scope(catalog, value)
        return value
    return scope(base_plan['final']), [scope(s) for s in base_plan['cv']]


def audit_scope(catalog, scope):
    by = {r['source_id']: r for r in catalog}
    require(len(by) == len(catalog) and scope['protocol_version'] == VERSION, 'Invalid mixed scope')
    ids = scope['variants']
    require(set(ids) in (set('ABCDE'), set('ABCDEF')) and all(len(v) == len(set(v)) for v in ids.values()), 'Invalid variant IDs')
    blocked_ids = scope['evaluation'] + scope['excluded_holdout']
    require(len(blocked_ids) == len(set(blocked_ids)), 'Duplicate holdout IDs')
    blocked = [by[s] for s in blocked_ids]
    require(all(r['source'] == 'original' for r in blocked), 'Non-original evaluation')
    groups = {r['cv_group_id'] for r in blocked}
    tokens = {t for r in blocked for t in ex.related_tokens(r, 'hagrid')}
    real = set(ids['A'])
    require(all(by[s]['source'] == 'original' and by[s]['split'] == 'train' for s in real), 'Invalid A')
    manual = {r['source_id'] for r in catalog if r['source'] == 'manual' and r['cv_group_id'] not in groups}
    synthetic = {r['source_id'] for r in catalog if r['source'] == 'synthetic' and r['parent_source_id'] in real and r['cv_group_id'] not in groups}
    if scope.get('pseudo_label_policy') == 'conventional_only_teacher_independent_CV':
        require(scope.get('fold') is not None, 'Conventional-only pseudo policy is for CV')
        synthetic = {s for s in synthetic if by[s]['method'] in v2.METHODS[:2]}
    require(set(ids['B']) == real | manual and set(ids['C']) == real | synthetic and set(ids['D']) == real | manual | synthetic, 'Incomplete mixed variants')
    expected = control_rows([by[s] for s in synthetic], 200, scope['seed'])
    require(ids['E'] == ids['A'] + [r['source_id'] for r in expected], 'Non-reproducible E')
    if 'F' in ids:
        require(ids['F'] == ids['B'] + [r['source_id'] for r in expected],
                'F must reuse the exact ordered B and E supplements')
    for members in ids.values():
        for sid in members:
            row = by[sid]
            require(row['split'] == 'train' and row['cv_group_id'] not in groups and
                    not ex.related_tokens(row, 'hagrid') & tokens, 'Mixed data leakage: ' + sid)
            if row['source'] == 'synthetic':
                parent = by[row['parent_source_id']]
                require(parent['source_id'] in real and parent['source'] == 'original', 'Held-out parent')
                require(all(row.get(k) == parent.get(k) for k in ('group_id', 'cv_group_id', 'user_id', 'label')), 'Stale inherited identity')
    require(scope['statistics'] == {k: ex.statistics([by[s] for s in v]) for k, v in ids.items()}, 'Stale scope statistics')
    return {'passed': True, 'checked_variants': len(ids), 'manual': len(manual), 'synthetic': len(synthetic), 'control': 200}


def extend_f_plan(catalog, plan, source):
    """Append F without resampling or changing any saved A–E scope."""
    result = deepcopy(plan)
    require('f_extension' not in plan and all(set(s['variants']) == set('ABCDE')
            for s in [plan['final'], *plan['cv']]), 'Expected an unchanged A–E source release')
    by = {r['source_id']: r for r in catalog}
    for scope in [result['final'], *result['cv']]:
        original = set(scope['variants']['A'])
        scope['variants']['F'] = scope['variants']['B'] + [s for s in scope['variants']['E'] if s not in original]
        scope['statistics']['F'] = ex.statistics([by[s] for s in scope['variants']['F']])
        scope['audit'] = audit_scope(catalog, scope)
    result.update(training_variants=['F'], f_extension=source)
    return result


def prepare_f(data, output, reference_series=None):
    """A small linked extension of a sealed release; never edit its corpus/plan."""
    data, output = local_path(data), local_path(output)
    plan = require_ready(data)
    require(plan['data_version'] == PSEUDO_VERSION and plan['cv_protocol'] == 'conventional_only_control',
            'F requires the sealed pseudo release with teacher-independent CV')
    source = {'data': relative(data), 'catalog_sha256': sha256(data / 'catalog.jsonl'),
              'plan_sha256': sha256(data / 'plan.json'), 'audit_sha256': sha256(data / 'audit.json')}
    from scripts.hagrid.train import configuration
    reference_series = local_path(reference_series or ROOT / '.local/repeats/hagrid_v2_pseudo_runs')
    reference = read(reference_series / 'series.json')
    require(reference['configuration'] == configuration() and reference['data_identity'] ==
            {'catalog.jsonl': source['catalog_sha256'], 'plan.json': source['plan_sha256']},
            'F must match the trained A–E configuration and corpus')
    initial = reference_series / 'initial_final.json'
    require(read(initial)['seed'] == configuration()['seed'], 'Different A–E initialization seed')
    source.update(initial_reference=relative(initial), initial_reference_sha256=sha256(initial),
                  initial_state_sha256=read(initial)['initial_state_sha256'])
    catalog = read_jsonl(data / 'catalog.jsonl')
    extended = extend_f_plan(catalog, plan, source)
    if output.exists():
        require(read(output / 'plan.json') == extended, 'Preserve existing F release; choose a fresh output')
        return check_f(output)
    checks = v2.audit_near_scopes(catalog, extended, read(data / 'audit.json')['near_images']['strict_pairs'])
    output.mkdir(parents=True)
    for name in ('catalog.jsonl', 'labels'):
        (output / name).symlink_to(os.path.relpath(data / name, output), target_is_directory=name == 'labels')
    write_json(output / 'plan.json', extended)
    write_json(output / 'audit.json', {'passed': True, 'training_ready': True,
        'catalog_sha256': source['catalog_sha256'], 'plan_sha256': sha256(output / 'plan.json'),
        'source': source, 'scope_checks': checks})
    return check_f(output)


def check_f(output):
    output = Path(output)
    plan, audit = read(output / 'plan.json'), read(output / 'audit.json')
    source = plan['f_extension']; data = local_path(ROOT / source['data'])
    require(data != output.resolve(), 'Recursive F extension')
    require('f_extension' not in read(data / 'plan.json'), 'F source must be an A–E release')
    result = check(data, verify_images=False)
    require(result['training_ready'], 'Source release is blocked')
    for name in ('catalog', 'plan', 'audit'):
        require(sha256(data / (name + ('.jsonl' if name == 'catalog' else '.json'))) == source[name + '_sha256'],
                'Changed F source: ' + name)
    initial = ROOT / source['initial_reference']
    require(sha256(initial) == source['initial_reference_sha256'] and
            read(initial)['initial_state_sha256'] == source['initial_state_sha256'] and
            read(initial)['seed'] == plan['seed'], 'Changed A–E initialization reference')
    catalog = read_jsonl(output / 'catalog.jsonl')
    require(sha256(output / 'catalog.jsonl') == source['catalog_sha256'] and
            audit['plan_sha256'] == sha256(output / 'plan.json') and audit['passed'] and audit['training_ready'],
            'Changed F release')
    require((output / 'labels').resolve() == (data / 'labels').resolve(), 'F must use unchanged source labels')
    require(plan == extend_f_plan(catalog, read(data / 'plan.json'), source), 'Changed F composition or A–E scopes')
    checks = v2.audit_near_scopes(catalog, plan, read(data / 'audit.json')['near_images']['strict_pairs'])
    require(audit['source'] == source and audit['catalog_sha256'] == source['catalog_sha256'] and
            audit['scope_checks'] == checks, 'Changed F audit')
    return dict(result, training_variants=['F'], planned_jobs=6,
                final_F=plan['final']['statistics']['F'],
                cv_F=[{'fold':s['fold'], 'train':len(s['variants']['F']), 'validation':len(s['evaluation'])} for s in plan['cv']],
                near_crossings=0)


def select_mixed(pool, generated, seed=SEED, allow_shortfall=False, class_targets=None):
    """All accepted generations first; conventional fills balanced class quotas."""
    selected, quotas = list(generated), {}
    class_targets = class_targets or {c: 1000 for c in CLASSES}
    for label in CLASSES:
        count = sum(r['label'] == label for r in generated)
        require(count <= class_targets[label], 'Generative class exceeds target: ' + label)
        needed = class_targets[label] - count
        cells = {m: [r for r in pool if r['label'] == label and r['method'] == m] for m in v2.METHODS[:2]}
        shortage = max(0, needed - sum(map(len, cells.values())))
        require(not shortage or allow_shortfall, f'Cannot meet {label} quota: accept at least {shortage} more reviewed generations')
        needed -= shortage
        # Alternate the extra item across classes; difference is at most one.
        first = 'geometric' if CLASSES.index(label) % 2 == 0 else 'photometric'
        counts = {m: needed // 2 + int(needed % 2 and m == first) for m in v2.METHODS[:2]}
        for m in v2.METHODS[:2]:
            if counts[m] > len(cells[m]):
                other = next(n for n in v2.METHODS[:2] if n != m)
                counts[other] += counts[m] - len(cells[m])
                counts[m] = len(cells[m])
        for m, n in counts.items():
            cell = cells[m]
            require(len(cell) >= n, f'Cannot meet quality/quota for {label}/{m}: {len(cell)} < {n}')
            selected.extend(sorted(cell, key=lambda r: v2.digest([seed, r['source_id']]))[:n])
        quotas[label] = {'generative': count, **counts, 'missing': shortage}
    return sorted(selected, key=lambda r: r['source_id']), quotas


def build(work=WORK, output=DEFAULT, pseudo_selection=None):
    work, output = Path(work), local_path(output)
    require(not output.exists(), 'Mixed releases are immutable; use a new --output')
    rows = checked_import(work)
    report = read(work / 'import_report.json')
    base = ROOT / report['base']
    v2.check(base, verify_images=False)
    canonical, pool = canonical_pool(base)
    old_plan = read(base / 'plan.json')
    reviews, generated = decisions(work), []
    pending = []
    for row in ([] if pseudo_selection else rows):
        if row['annotation_status'] != 'pending_human_review': continue
        if row['source_id'] not in reviews:
            pending.append(row['source_id']); continue
        review = reviews[row['source_id']]
        validate_review(row, review)
        if review['status'] != 'accepted': continue
        row = deepcopy(row)
        row.update(annotation_status='accepted', review=review, labels=review['labels'], bboxes=review['bboxes'])
        row['yolo_boxes'] = [[CLASSES.index(c), *ex.xywh_to_yolo(b)] for c, b in zip(row['labels'], row['bboxes'])]
        generated.append(row)
    class_targets = {c: 1000 for c in CLASSES}
    visual_snapshot = []
    if pseudo_selection:
        pseudo_selection = Path(pseudo_selection)
        screen, _, _ = checked_selection(pseudo_selection)
        require((ROOT / screen['work']).resolve() == work.resolve(), 'Different pseudo import')
        visual_snapshot = sorted(visual_decisions(pseudo_selection).values(), key=lambda r: r['source_id'])
        generated = pseudo_generated(pseudo_selection, visual_snapshot)
        class_targets = nearest_class_targets(pool, generated)
        reviews = {}
    synthetic, quotas = select_mixed(pool, generated, allow_shortfall=bool(pending), class_targets=class_targets)
    catalog = sorted([r for r in canonical if r['source'] != 'synthetic'] + synthetic, key=lambda r: r['source_id'])
    final, folds = scopes_for(catalog, old_plan)
    require(v2.registry_digest(catalog, folds) == old_plan['group_registry_sha256'], 'Canonical CV registry changed')
    output.mkdir(parents=True)
    inputs = {relative(base / p): sha256(base / p) for p in ('catalog.jsonl', 'plan.json', 'audit.json')}
    inputs.update({relative(work / p): sha256(work / p) for p in ('candidates.jsonl', 'import_report.json')})
    # Freeze the decisions used for this release. Later review edits produce another release.
    write_jsonl(output / 'review_snapshot.jsonl', sorted(reviews.values(), key=lambda r: r['source_id']))
    inputs[relative(output / 'review_snapshot.jsonl')] = sha256(output / 'review_snapshot.jsonl')
    if pseudo_selection:
        write_jsonl(output / 'pseudo_visual_snapshot.jsonl', visual_snapshot)
        for path in [output / 'pseudo_visual_snapshot.jsonl', *[pseudo_selection / p for p in
                     ('selection.json', 'selected.jsonl', 'screening.jsonl', 'visual_decisions.jsonl')],
                     *[work / p for p in ('proposals.jsonl', 'inference.json')]]:
            if path.name != 'visual_decisions.jsonl': inputs[relative(path)] = sha256(path)
    plan = {'schema_version': 1, 'dataset': 'hagrid', 'data_version': PSEUDO_VERSION if pseudo_selection else VERSION, 'seed': SEED,
            'annotation_mode': 'pseudo' if pseudo_selection else 'human_reviewed',
            'class_targets': class_targets,
            'classes': list(CLASSES), 'variants': ex.VARIANTS, 'methods': list(v2.METHODS),
            'group_registry_sha256': old_plan['group_registry_sha256'], 'main_splits': old_plan['main_splits'],
            'base': relative(base), 'import_work': relative(work), 'class_method_quotas': quotas,
            'target_counts': {'original': 4000, 'manual': 200, 'synthetic': 4000},
            'actual_synthetic': dict(Counter(r['method'] for r in synthetic)),
            'training_ready': False, 'status': 'awaiting_human_review' if pending else 'audit_pending',
            'pending_human_review': pending, 'accepted_generated': len(generated),
            'selection_policy': 'all_accepted_generations_then_seeded_classical_fill; E_50_per_class_proportional_methods',
            'input_sha256': inputs, 'final': final, 'cv': folds, 'model_metrics_computed': False}
    if pseudo_selection:
        plan.update(pseudo_selection=relative(pseudo_selection),
                    class_target_policy='nearest_available_balance_4000_user_authorized',
                    selection_policy='all_QC_passed_nonexcluded_pseudolabels_then_seeded_classical_fill',
                    accepted_generated=0, pseudo_labeled=len(generated), visual_review_statistics={
                        'included_visually_reviewed': sum(r['visual_review'].get('visually_reviewed', False) for r in generated),
                        'included_not_visually_reviewed': sum(not r['visual_review'].get('visually_reviewed', False) for r in generated),
                        'included_human_visually_reviewed': sum(r['visual_review'].get('human_visual_reviewed', False) for r in generated),
                        'included_assistant_visually_reviewed': sum(r['visual_review'].get('assistant_visual_reviewed', False) for r in generated),
                        'excluded': sum(r['excluded'] for r in visual_snapshot)},
                    bbox_annotation_origin='automatic_YOLO; never_claimed_human',
                    pseudo_use_authorized=True)
    write_jsonl(output / 'catalog.jsonl', catalog)
    # Audit actual YOLO files ahead of training rather than just the formula.
    for row in catalog:
        ex.write_yolo_label(output / 'labels' / (ex.safe_name(row['source_id']) + '.txt'), row)
    write_json(output / 'plan.json', plan)
    print('Mixed catalog:', len(catalog), '; auditing images and all 30 compositions...', flush=True)
    thumbs = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, (row, thumb) in enumerate(zip(catalog, executor.map(fingerprint, catalog)), 1):
            thumbs[row['source_id']] = thumb
            if i % 1000 == 0: print('Mixed image audit:', i, flush=True)
    near = v2.near_audit(catalog, thumbs, v2.configuration())
    for field in ('source_id', 'sha256', 'pixel_sha256'):
        require(len({r[field] for r in catalog}) == len(catalog), 'Duplicate mixed ' + field)
    require(not near['unresolved_pairs'], 'Unresolved near dependencies: ' + str(near['unresolved_pairs'][:3]))
    scope_checks = v2.audit_near_scopes(catalog, plan, near['strict_pairs'])
    # Same-group historical perceptual relatives stay recorded; no generated near duplicate enters.
    # Conventional geometric/photo variants are intentionally related to their own parent.
    plan.update(near_audit_sha256=v2.digest(near), training_ready=not pending,
                status='ready' if not pending else 'awaiting_human_review')
    write_jsonl(output / 'catalog.jsonl', catalog)
    write_json(output / 'plan.json', plan)
    audit = {'passed': True, 'training_ready': not pending, 'created_at': now(),
             'catalog_sha256': sha256(output / 'catalog.jsonl'), 'plan_sha256': sha256(output / 'plan.json'),
             'near_images': near, 'scope_checks': scope_checks,
             'pending_human_review': len(pending), 'accepted_generated': 0 if pseudo_selection else len(generated),
             'pseudo_labeled': len(generated) if pseudo_selection else 0,
             'counts': dict(Counter(r['source'] for r in catalog)), 'class_method_quotas': quotas,
             'bbox_objects': sum(len(r['bboxes']) for r in catalog),
             'label_files_sha256': {p.name: sha256(p) for p in sorted((output / 'labels').glob('*.txt'))}}
    write_json(output / 'audit.json', audit)
    if pseudo_selection: return finalize_pseudo_protocol(output)
    return check(output, verify_images=False)


def finalize_pseudo_protocol(output):
    """Seal the unused new release after pixel audit; protect CV from its global teacher."""
    output = local_path(output)
    catalog, plan, audit = read_jsonl(output / 'catalog.jsonl'), read(output / 'plan.json'), read(output / 'audit.json')
    require(plan['data_version'] == PSEUDO_VERSION and
            sha256(output / 'catalog.jsonl') == audit['catalog_sha256'] and
            sha256(output / 'plan.json') == audit['plan_sha256'], 'Not an intact new pseudo release')
    if plan.get('cv_protocol') == 'conventional_only_control': return check(output, verify_images=False)
    # No historical models/results are modified. Seal before preparing any new series.
    for path in (ROOT / '.local/repeats').glob('*/series.json'):
        saved = read(path)
        require(Path(saved.get('data_dir', '/missing')).resolve() != output, 'Data is already bound to a training series')
    work = ROOT / plan['import_work']
    inference = read(work / 'inference.json')
    checkpoint = ROOT / inference['checkpoint']
    identity_path = checkpoint.parents[2] / 'identity.json'
    identity = read(identity_path)
    by = {r['source_id']: r for r in catalog}
    teacher_ids = [r[0] for r in identity['train']]
    require(set(teacher_ids) == set(plan['final']['variants']['A']), 'Unknown teacher training membership')
    require(all([by[sid]['source_id'], by[sid]['sha256'], by[sid]['yolo_boxes']] == saved
                for sid, saved in zip(teacher_ids, identity['train'])), 'Teacher image/label identity mismatch')
    require(sha256(checkpoint) == inference['checkpoint_sha256'], 'Teacher checkpoint changed')
    teacher = {'checkpoint_sha256': inference['checkpoint_sha256'], 'identity': relative(identity_path),
               'identity_sha256': sha256(identity_path), 'training_source_ids': teacher_ids,
               'use': 'final_holdout_pseudolabels_only; excluded_from_all_CV_training'}
    write_json(output / 'teacher_provenance.json', teacher)
    plan['teacher_provenance'] = relative(output / 'teacher_provenance.json')
    for path in (output / 'teacher_provenance.json', identity_path): plan['input_sha256'][relative(path)] = sha256(path)
    plan['cv_protocol'] = 'conventional_only_control'
    plan['final_protocol'] = 'original_manual_mixed_synthetic_with_automatic_pseudolabels'
    plan['final'], plan['cv'] = scopes_for(catalog, read(ROOT / plan['base'] / 'plan.json'))
    audit['scope_checks'] = v2.audit_near_scopes(catalog, plan, audit['near_images']['strict_pairs'])
    audit['teacher_leakage'] = {'final_validation_test_teacher_overlap': 0,
        'CV_pseudo_images_used': 0, 'CV_scope': 'classical_augmentation_control_not_full_pseudo_pipeline'}
    write_json(output / 'plan.json', plan)
    audit['plan_sha256'] = sha256(output / 'plan.json')
    write_json(output / 'audit.json', audit)
    return check(output, verify_images=False)


def check(output=DEFAULT, verify_images=True):
    output = Path(output)
    if 'f_extension' in read(output / 'plan.json'):
        return check_f(output)
    catalog, plan, audit = read_jsonl(output / 'catalog.jsonl'), read(output / 'plan.json'), read(output / 'audit.json')
    require(plan['data_version'] in (VERSION, PSEUDO_VERSION) and audit['passed'], 'Not a valid mixed release')
    pseudo = plan['data_version'] == PSEUDO_VERSION
    require((plan.get('annotation_mode', 'human_reviewed') == 'pseudo') == pseudo, 'Annotation mode/version mismatch')
    require(audit['catalog_sha256'] == sha256(output / 'catalog.jsonl') and audit['plan_sha256'] == sha256(output / 'plan.json'), 'Changed release files')
    require(all(sha256(ROOT / p) == h for p, h in plan['input_sha256'].items()), 'Changed release input')
    base = ROOT / plan['base']
    canonical, pool = canonical_pool(base)
    base_plan = read(base / 'plan.json')
    real = [r for r in canonical if r['source'] != 'synthetic']
    by = {r['source_id']: r for r in catalog}
    require(len(by) == len(catalog), 'Duplicate mixed IDs')
    require(plan['target_counts'] == {'original': 4000, 'manual': 200, 'synthetic': 4000}, 'Mixed target counts')
    shortfall = sum(q['missing'] for q in plan['class_method_quotas'].values())
    require(Counter(r['source'] for r in catalog) == {'original': 4000, 'manual': 200, 'synthetic': 4000 - shortfall}, 'Mixed corpus counts')
    require(not plan['training_ready'] or shortfall == 0, 'Ready release misses exact quotas')
    for parent in real:
        require(by[parent['source_id']] == parent, 'Original/Manual canonical row changed')
    generated = [r for r in catalog if r['source'] == 'synthetic' and r['method'] == 'generative']
    imported = {r['source_id']: r for r in read_jsonl(ROOT / plan['import_work'] / 'candidates.jsonl')}
    snapshot = {r['source_id']: r for r in read_jsonl(output / 'review_snapshot.jsonl')}
    if pseudo:
        require(plan.get('pseudo_use_authorized') is True and
                plan['class_target_policy'] == 'nearest_available_balance_4000_user_authorized', 'Unauthorized pseudo protocol')
        require(plan['class_targets'] == nearest_class_targets(pool, generated, seed=plan['seed']), 'Pseudo class targets changed')
        snapshot_visual = read_jsonl(output / 'pseudo_visual_snapshot.jsonl')
        reproduced = pseudo_generated(ROOT / plan['pseudo_selection'], snapshot_visual)
        require(sorted(generated, key=lambda r: r['source_id']) == sorted(reproduced, key=lambda r: r['source_id']), 'Pseudo provenance/labels do not reproduce')
        require(not snapshot, 'Pseudo labels cannot claim human bbox review')
        require(plan.get('cv_protocol') == 'conventional_only_control', 'Unsealed pseudo CV: global teacher would leak validation labels')
        teacher = read(ROOT / plan['teacher_provenance'])
        teacher_identity = read(ROOT / teacher['identity'])
        require(sha256(ROOT / teacher['identity']) == teacher['identity_sha256'] and
                teacher['training_source_ids'] == [r[0] for r in teacher_identity['train']], 'Teacher provenance changed')
        require(set(teacher['training_source_ids']) == set(plan['final']['variants']['A']) and
                not set(teacher['training_source_ids']) & set(plan['final']['evaluation'] + plan['final']['validation']), 'Teacher main holdout leakage')
        screen = read(ROOT / plan['pseudo_selection'] / 'selection.json')
        require(teacher['checkpoint_sha256'] == screen['checkpoint_sha256'], 'Different pseudo teacher')
        require(all(not any(by[s]['source'] == 'synthetic' and by[s]['method'] == 'generative' for s in ids)
                    for scope in plan['cv'] for ids in scope['variants'].values()), 'Global teacher pseudo labels entered CV')
    for row in ([] if pseudo else generated):
        original = imported[row['source_id']]
        require(original['annotation_status'] == 'pending_human_review', 'Excluded imported candidate entered release')
        validate_review(original, snapshot[row['source_id']])
        require(row['review'] == snapshot[row['source_id']] and row['review']['status'] == 'accepted', 'Unconfirmed output annotation')
        require(row['bboxes'] == row['review']['bboxes'] and row['labels'] == row['review']['labels'], 'Review annotation changed')
        require(all(row[k] == original[k] for k in ('path', 'sha256', 'pixel_sha256', 'parent_source_id', 'label', 'generation', 'historical_receipt')), 'Imported provenance changed')
    class_targets = plan.get('class_targets', {c: 1000 for c in CLASSES})
    if not pseudo: require(class_targets == {c: 1000 for c in CLASSES}, 'Human-reviewed mixed quotas changed')
    expected, quotas = select_mixed(pool, generated, plan['seed'], allow_shortfall=bool(plan['pending_human_review']), class_targets=class_targets)
    require(quotas == plan['class_method_quotas'], 'Mixed quotas changed')
    require({r['source_id'] for r in expected} == {r['source_id'] for r in catalog if r['source'] == 'synthetic'}, 'Mixed selection does not reproduce')
    expected_by = {r['source_id']: r for r in expected}
    for row in catalog:
        if row['source'] == 'synthetic' and row['method'] != 'generative':
            require(row == expected_by[row['source_id']], 'Classical image/annotation provenance changed')
    require(Counter(r['label'] for r in expected) == {c: class_targets[c] - quotas[c]['missing'] for c in CLASSES}, 'Mixed synthetic class target mismatch')
    require(v2.registry_digest(catalog, plan['cv']) == plan['group_registry_sha256'] == base_plan['group_registry_sha256'], 'Stale mixed registry')
    final, folds = scopes_for(catalog, base_plan)
    require(final == plan['final'] and folds == plan['cv'], 'Mixed CV/final assignments changed')
    pending = [] if pseudo else [r['source_id'] for r in imported.values() if r['annotation_status'] == 'pending_human_review' and r['source_id'] not in snapshot]
    accepted = {sid for sid, r in snapshot.items() if r['status'] == 'accepted'}
    if not pseudo: require(accepted == {r['source_id'] for r in generated}, 'Accepted generation omitted from release')
    require(plan['pending_human_review'] == pending and plan['training_ready'] == audit['training_ready'] == (not pending), 'Invalid readiness')
    for row in catalog:
        require(row['labels'] and len(row['labels']) == len(row['bboxes']) and all(c in CLASSES for c in row['labels']), 'Invalid class/box count')
        yolo = [[CLASSES.index(c), *ex.xywh_to_yolo(b)] for c, b in zip(row['labels'], row['bboxes'])]
        require(row['yolo_boxes'] == yolo, 'JSONL YOLO metadata mismatch')
        label = output / 'labels' / (ex.safe_name(row['source_id']) + '.txt')
        actual = [[float(v) for v in line.split()] for line in label.read_text().splitlines()]
        require(np.asarray(actual).shape == np.asarray(yolo).shape and np.allclose(actual, yolo, atol=6e-9, rtol=0), 'YOLO label file mismatch')
        require(sha256(label) == audit['label_files_sha256'][label.name], 'Changed YOLO file')
        if row['source'] == 'synthetic':
            parent = by[row['parent_source_id']]
            require(parent['source'] == 'original' and parent['split'] == row['split'] == 'train', 'Invalid synthetic parent')
            require(all(row.get(k) == parent.get(k) for k in ('group_id', 'cv_group_id', 'user_id', 'label')), 'Stale canonical parent inheritance')
            if row['method'] == 'generative':
                require(sha256(ROOT / row['receipt_path']) == row['receipt_sha256'], 'Changed generation receipt')
        if verify_images:
            pixels, dhash, _ = v2.inspect_image(row)
            require(pixels == row['pixel_sha256'] and dhash == row['dhash_64'], 'Changed pixels')
        else:
            require(sha256(ROOT / row['path']) == row['sha256'], 'Changed image bytes')
    for key in ('sha256', 'pixel_sha256'):
        require(len({r[key] for r in catalog}) == len(catalog), 'Exact duplicates')
    require(not audit['near_images']['unresolved_pairs'] and v2.digest(audit['near_images']) == plan['near_audit_sha256'], 'Changed near audit')
    v2.audit_near_scopes(catalog, plan, audit['near_images']['strict_pairs'])
    return {'passed': True, 'data_version': plan['data_version'], 'annotation_mode': plan.get('annotation_mode', 'human_reviewed'),
            'class_targets': class_targets, 'records': len(catalog), 'training_ready': plan['training_ready'],
            'pending_human_review': len(pending), 'accepted_generated': 0 if pseudo else len(generated),
            'pseudo_labeled': len(generated) if pseudo else 0,
            'synthetic_methods': plan['actual_synthetic'], 'main_splits': plan['main_splits'],
            'cv_evaluation_sizes': [len(s['evaluation']) for s in plan['cv']]}


def require_ready(output=DEFAULT):
    result = check(output, verify_images=False)
    require(result['training_ready'], 'Mixed release is blocked: complete its annotation protocol and build a NEW release')
    plan = read(Path(output) / 'plan.json')
    if plan['data_version'] == PSEUDO_VERSION:
        live = {sid for sid, r in visual_decisions(ROOT / plan['pseudo_selection']).items() if r['excluded']}
        snapshot_data = ROOT / plan['f_extension']['data'] if 'f_extension' in plan else Path(output)
        saved = {r['source_id'] for r in read_jsonl(snapshot_data / 'pseudo_visual_snapshot.jsonl') if r['excluded']}
        require(live == saved, 'Visual exclusions changed; build a new pseudo release before training')
    return plan


def reuse_report(data=DEFAULT, historical=None):
    """Evidence for reuse must cover actual ordered tensors AND training implementation."""
    from scripts.hagrid.train import configuration
    historical = Path(historical or ROOT / '.local/hagrid_main_import/20261214_134855/results/main')
    catalog, plan = read_jsonl(Path(data) / 'catalog.jsonl'), read(Path(data) / 'plan.json')
    by = {r['source_id']: r for r in catalog}
    identity = read(historical / 'A_final/identity.json')
    def tensors(ids):
        return [[by[s]['source_id'], by[s]['sha256'], by[s]['yolo_boxes']] for s in ids]
    old_code = identity['environment']['code_sha256']
    evidence = {'ordered_train_ids_hashes_boxes_match': tensors(plan['final']['variants']['A']) == identity['train'],
                'ordered_validation_ids_hashes_boxes_match': tensors(plan['final']['validation']) == identity['evaluation'],
                'seed_matches': identity['seed'] == configuration()['seed'],
                'epochs_match': identity['configuration']['epochs'] == configuration()['epochs'],
                'train_parameters_match': identity['configuration']['hagrid']['train'] == configuration()['hagrid']['train'],
                'historical_training_code_available_and_matches': all((ROOT / p).is_file() and sha256(ROOT / p) == h for p, h in old_code.items()),
                'required_exact_ap_epoch_statistics_available': (historical / 'A_final/epoch_statistics').is_dir()}
    result = {'A_final_reusable': all(evidence.values()), 'evidence': evidence,
              'historical_checkpoint': relative(historical / 'A_final/run/weights/last.pt'),
              'historical_checkpoint_sha256': sha256(historical / 'A_final/run/weights/last.pt'),
              'CV': 'Retrain all 25 runs: canonical CV assignments changed',
              'B_C_D_E_final': 'Retrain: corrected Manual and/or replaced Synthetic',
              'decision': 'Create a consistent new A–E series; historical results are not overwritten'}
    timings = []
    for folder in sorted(historical.iterdir()):
        if not (folder / 'timing.json').exists(): continue
        epochs = read(folder / 'timing.json')['epochs']
        timings.append({'run': folder.name, 'epochs': len(epochs),
                        'epoch_seconds_sum': sum(e['epoch_seconds'] for e in epochs),
                        'train_seconds': sum(e['train_seconds'] for e in epochs),
                        'validation_seconds': sum(e['validation_seconds'] for e in epochs)})
    result['historical_timings'] = timings
    result['estimated_hours_same_hardware'] = {
        'final_A_E_epoch_time_only': sum(r['epoch_seconds_sum'] for r in timings if r['run'].endswith('_final')) / 3600,
        'CV_25_epoch_time_only': sum(r['epoch_seconds_sum'] for r in timings if '_cv' in r['run']) / 3600,
        'caveat': 'GTX 1660 SUPER 6 GiB; excludes setup, Test, robustness, FID; new images/annotation counts can change throughput'}
    write_json(Path(data) / 'reuse_and_timing.json', result)
    return result


def run_jobs(data, series, device='0', phase='final', variants=None, dry_run=False):
    from scripts.hagrid import train
    import subprocess
    import sys
    require_ready(data)
    series = local_path(series)
    manifest = train.checked_series(series) if (series / 'series.json').exists() else train.prepare_series(series, data, variants=variants)
    require(Path(manifest['data_dir']).resolve() == Path(data).resolve(), 'Different series dataset')
    if variants is not None:
        require(list(dict.fromkeys(j['variant'] for j in manifest['jobs'])) == list(variants), 'Different selected variants')
    jobs = [j for j in manifest['jobs'] if (phase == 'final') == (j['fold'] is None)]
    if dry_run:
        return {'dry_run': True, 'jobs': jobs, 'configuration': manifest['configuration'], 'training_started': False}
    for job in jobs:
        folder = series / job['name']
        if folder.exists():
            receipt = read(folder / 'training.json')
            history = read(folder / 'history.json')
            require(receipt['status'] == history['status'] == 'completed' and
                    receipt['configuration_sha256'] == manifest['configuration_sha256'] and
                    len(history['epochs']) == manifest['configuration']['epochs'] and
                    sha256(folder / receipt['checkpoint']) == receipt['checkpoint_sha256'] and
                    sha256(folder / 'history.json') == receipt['history_sha256'],
                    'Incomplete/changed run; preserved, no automatic overwrite: ' + job['name'])
            continue
        command = [sys.executable, '-B', '-m', 'scripts.hagrid.train', '--run', '--variant', job['variant'],
                   '--output', str(series), '--data', str(data), '--device', device]
        if job['fold'] is not None: command += ['--fold', str(job['fold'])]
        subprocess.run(command, cwd=ROOT, check=True)
    train.completed(series, finals_only=phase == 'final')
    return {'completed_phase': phase, 'series': relative(series)}


def refresh(series, finals_only=False, repeats=2000, analyse=True):
    """Only real completed histories, exact validator AP and saved Test predictions."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.hagrid import evaluate
    from scripts.metrics import detection_counts
    from scripts.visualization import hagrid_learning_curves
    series = Path(series)
    analysis = evaluate.analyse_run(series, repeats, finals_only=finals_only) if analyse else series/'analysis'
    figures = analysis / 'figures'; figures.mkdir(exist_ok=True)
    frame = pd.read_csv(analysis / 'epoch_metrics.csv')
    if not finals_only:
        curves = hagrid_learning_curves(analysis)
        for name, figure in curves.items():
            figure.savefig(figures / (name + '.png'), dpi=160); plt.close(figure)
        cv = pd.read_csv(analysis / 'cv_runs.csv')
        cv.groupby('variant')[['map50', 'map50_95']].agg(['mean', 'std']).to_csv(analysis / 'cv_mean_sd.csv')
    # Fixed Validation has one trajectory per variant. No invented CV SD or epochs.
    for metric, columns in [('loss', ['train/box_loss', 'train/cls_loss', 'train/l1_loss', 'val/box_loss', 'val/cls_loss', 'val/l1_loss']),
                            ('map', ['map50_full', 'map50_95_full'])]:
        figure, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3), squeeze=False, layout='constrained')
        for ax, column in zip(axes[0], columns):
            for variant, group in frame[frame.fold.isna()].groupby('variant'):
                group = group.sort_values('epoch')
                require(group.epoch.tolist() == list(range(1, 41)), 'Incomplete actual final history')
                ax.plot(group.epoch, group[column], label=variant)
            ax.set(title=column, xlabel='Epoch'); ax.legend()
        figure.savefig(figures / ('final_' + metric + '.png'), dpi=160); plt.close(figure)
    variants = [j['variant'] for j in read(series / 'series.json')['jobs'] if j['fold'] is None]
    figure, axes = plt.subplots(1, len(variants), figsize=(max(4, 3.6 * len(variants)), 4), layout='constrained', squeeze=False)
    per_class_pr = []
    for ax, variant in zip(axes[0], variants):
        test = series / 'test' / ('clean_' + variant)
        matrix = np.asarray(read(test / 'detection_metrics.json')['confusion_matrix'])
        truth = read(test / 'ground_truth.json')['rows']
        predictions = {r['source_id']: r for r in read_jsonl(test / 'predictions.jsonl')}
        for cls, label in enumerate(CLASSES):
            counts = np.zeros(3, dtype=int)
            for row in truth:
                selected = [(c, b) for c, b in zip(row['labels'], row['bboxes']) if c == label]
                gt = dict(row, labels=[c for c, _ in selected], bboxes=[b for _, b in selected])
                p = predictions[row['source_id']]
                selected_pred = [(c, b, conf) for c, b, conf in zip(p['class_id'], p['xyxyn'], p['confidence']) if c == cls]
                pred = dict(class_id=[c for c, _, _ in selected_pred], xyxyn=[b for _, b, _ in selected_pred], confidence=[v for _, _, v in selected_pred])
                counts += detection_counts(gt, pred)[0]
            tp, fp, fn = map(int, counts)
            per_class_pr.append({'variant': variant, 'class': label, 'tp': tp, 'fp': fp, 'fn': fn,
                                 'precision': tp / (tp + fp) if tp + fp else 0,
                                 'recall': tp / (tp + fn) if tp + fn else 0,
                                 'confidence': .25, 'matching_iou': .5})
        ax.imshow(matrix, cmap='Blues'); ax.set(title=variant, xlabel='Predicted', ylabel='True')
        ax.set_xticks(range(5), [*CLASSES, 'background'], rotation=90)
        ax.set_yticks(range(5), [*CLASSES, 'background'])
        for (i, j), value in np.ndenumerate(matrix): ax.text(j, i, str(value), ha='center', va='center', fontsize=7)
    figure.savefig(figures / 'test_confusion.png', dpi=160); plt.close(figure)
    pd.DataFrame(per_class_pr).to_csv(analysis / 'per_class_precision_recall.csv', index=False)
    # A separate notebook reads this release's outputs; historical notebooks/results stay intact.
    cv_note = ('\nФинальные модели: mixed+pseudo. CV: отдельный контроль классических аугментаций; '
               'псевдометки глобального учителя в CV исключены.') if read(analysis / 'analysis.json').get('cv_protocol') == 'conventional_only_control' else ''
    cells = [
        {'cell_type': 'markdown', 'metadata': {}, 'source': ['# Новая серия HaGRID mixed\n', 'Только фактические новые результаты. Историческая серия не подмешивается.' + cv_note]},
        {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': [
            'from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n',
            f'analysis = Path({str(analysis)!r})\n',
            "for name in ['final_validation', 'test_models', 'per_class', 'bootstrap_intervals']:\n    display(pd.read_csv(analysis / (name + '.csv')))\n",
            "if (analysis / 'cv_mean_sd.csv').exists(): display(pd.read_csv(analysis / 'cv_mean_sd.csv', header=[0,1]))\n",
            "for path in sorted((analysis / 'figures').glob('*.png')): display(Image(filename=str(path)))\n"]}]
    write_json(analysis / 'hagrid_mixed_results.ipynb', {'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'cells': cells})
    return {'analysis': relative(analysis), 'finals_only': finals_only, 'metrics': 'actual_saved_outputs_only'}


def quality_update(data=DEFAULT, device='auto'):
    """Equal-size class-balanced FID and one shared t-SNE; Train images only."""
    from scripts.hagrid import quality
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    require_ready(data)
    data_version = read(Path(data) / 'plan.json')['data_version']
    catalog = read_jsonl(Path(data) / 'catalog.jsonl')
    names = {'geometric': 'Geometric', 'photometric': 'Photometric', 'generative': 'Generative'}
    rows = []
    for saved in catalog:
        if saved['source'] == 'original' and saved['split'] != 'train': continue
        row = dict(saved, primary_class=saved['label'])
        row['dataset'] = 'Original Train' if row['source'] == 'original' else ('Manual' if row['source'] == 'manual' else names[row['method']])
        row.setdefault('parent_source_id', row['source_id'])
        rows.append(row)
    groups = {g: [r for r in rows if r['dataset'] == g] for g in ['Original Train', 'Manual', *names.values()]}
    groups['Synthetic'] = [r for r in rows if r['source'] == 'synthetic']
    comparisons = [g for g in ['Geometric', 'Photometric', 'Generative', 'Synthetic']
                   if all(sum(r['label'] == c for r in groups[g]) >= 50 for c in CLASSES)]
    skipped = {g: 'Insufficient data for balanced four-class FID (protocol minimum: 50 per class)'
               for g in ['Geometric', 'Photometric', 'Generative', 'Synthetic'] if g not in comparisons}
    per_class = min(250, min(sum(r['label'] == c for r in groups[g]) for g in ['Original Train', *comparisons] for c in CLASSES))
    require(per_class >= 2, 'Insufficient class-balanced FID samples')
    def sample(values, n):
        return [r['source_id'] for c in CLASSES for r in sorted((r for r in values if r['label'] == c), key=lambda r: v2.digest([SEED, r['source_id']]))[:n]]
    plan = {'seed': SEED, 'data_version': data_version, 'catalog_sha256': sha256(Path(data) / 'catalog.jsonl'),
            'fid_per_class': per_class, 'fid_minimum_per_class': 50,
            'fid': {g: sample(groups[g], per_class) for g in ['Original Train', *comparisons]},
            'tsne': {g: [r['source_id'] for r in quality.stratified_sample(groups[g], min(400, len(groups[g])), SEED)]
                     for g in ['Original Train', 'Manual', 'Geometric', 'Photometric', 'Generative'] if groups[g]},
            'sampling': 'seeded_class_balanced_without_Test; common_size_for_all_FID_comparisons',
            'limitations': 'Descriptive FID; correlated children and finite-sample bias; t-SNE does not establish quality'}
    plan['feature_ids'] = sorted({s for values in [*plan['fid'].values(), *plan['tsne'].values()] for s in values})
    out = Path(data) / 'quality'; out.mkdir(exist_ok=True)
    if (out / 'sampling_plan.json').exists(): require(read(out / 'sampling_plan.json') == plan, 'Changed quality sampling plan')
    write_json(out / 'sampling_plan.json', plan)
    config = quality.load_config(); config.update(seed=SEED, device=('cuda:' + device if device.isdigit() else device),
                                                 feature_reuse_dir='.local/hagrid_synthetic_quality')
    quality.features(config, rows, out)
    signature, _ = quality.feature_signature(config, quality.required_features(rows, plan))
    features, positions = quality.load_feature_cache(out, signature)
    reference = np.asarray(features[[positions[s] for s in plan['fid']['Original Train']]])
    fid = {g: {'fid': quality.fid_from_features(reference, np.asarray(features[[positions[s] for s in plan['fid'][g]]])),
               'n_reference': len(reference), 'n_comparison': len(plan['fid'][g])} for g in comparisons}
    write_json(out / 'fid_results.json', {'data_version': data_version, 'sampling_plan_sha256': sha256(out / 'sampling_plan.json'),
               'feature_signature': signature, 'main': fid, 'skipped': skipped,
               'manual_fid': 'Not computed: 200 images and rank-deficient 2048-dimensional covariance'})
    quality.tsne(config, rows, out)
    frame = pd.read_csv(out / 'tsne_coordinates.csv')
    figure, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    for group, values in frame.groupby('dataset'): ax.scatter(values.x, values.y, s=8, alpha=.5, label=group)
    ax.legend(); ax.set(title='One shared Inception → PCA → t-SNE projection')
    figure.savefig(out / 'tsne.png', dpi=160); plt.close(figure)
    return {'quality': relative(out), 'FID': fid}


def package(data=DEFAULT, work=WORK, output=None):
    """Portable Linux GPU kit, including a blocked preview if reviews are pending."""
    data, work = Path(data), Path(work)
    # build() already decoded pixels. Rehash every packed file below; unchanged
    # bytes imply the same decoded pixels without repeating the expensive decode.
    check(data, verify_images=False)
    output = local_path(output or ROOT / '.local/repeats/hagrid_mixed_gpu.tar.gz')
    require(not output.exists(), 'Preserve existing transfer packages')
    files = set()
    def add(path):
        path = Path(path).resolve()
        if path == v2.CONFIG.resolve(): return  # Written from archived bytes below.
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(), 'Invalid package file: ' + str(path))
        files.add(path)
    for directory in ('scripts', 'configs', 'tests'):
        for p in (ROOT / directory).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts: add(p)
    for p in ROOT.glob('requirements*.txt'): add(p)
    add(ROOT / 'docs/datasets.md')
    # The consolidated dataset protocol is included above.
    # Include metadata inputs recursively, not the historical SDXL source bundles or old models.
    pending = [data, ROOT / read(data / 'plan.json')['base']]
    for directory in pending:
        for p in directory.glob('*.json*'): add(p)
        for p in directory.glob('*.md'): add(p)
        if (directory / 'labels').exists():
            for p in (directory / 'labels').glob('*.txt'): add(p)
        plan = read(directory / 'plan.json')
        for p in plan.get('input_sha256', {}): add(ROOT / p)
        for r in read_jsonl(directory / 'catalog.jsonl'): add(ROOT / r['path'])
    add(ROOT / v2.configuration()['catalog']); add(ROOT / v2.configuration()['plan'])
    add(v2.CONFIG)
    for p in work.glob('*.json*'): add(p)
    release_plan = read(data / 'plan.json')
    if release_plan.get('pseudo_selection'):
        require_ready(data)
        for p in (ROOT / release_plan['pseudo_selection']).rglob('*'):
            if p.is_file(): add(p)
    report = read(work / 'import_report.json')
    for item in report['archives']: add(ROOT / item['path'])
    for r in read_jsonl(work / 'candidates.jsonl'):
        add(ROOT / r['path'])
        if r.get('receipt_path'): add(ROOT / r['receipt_path'])
    # All pre-existing conventional candidates are needed to reproduce selection after reviews.
    for r in read_jsonl(ROOT / v2.configuration()['catalog']):
        if r['source'] == 'synthetic': add(ROOT / r['path'])
    for p in (ROOT / 'data/annotations/hagrid').glob('*'):
        if p.is_file(): add(p)
    # Reuse the pinned local Inception weights without a network download on the GPU host.
    from scripts.hagrid import quality
    for p in (ROOT / quality.load_config()['model_cache'] / 'checkpoints').glob('*'):
        if p.is_file(): add(p)
    pseudo_root = (ROOT / release_plan['pseudo_selection']).resolve() if release_plan.get('pseudo_selection') else None
    frozen = {p: p.read_bytes() for p in files if
              (p.parent == work.resolve() and p.suffix in ('.json', '.jsonl')) or
              (pseudo_root is not None and p.parent == pseudo_root and p.suffix in ('.json', '.jsonl')) or
              p.relative_to(ROOT).parts[0] in ('scripts', 'configs', 'tests', 'docs') or
              p.name.startswith('requirements')}
    import hashlib
    hashes = {relative(p): hashlib.sha256(frozen[p]).hexdigest() if p in frozen else sha256(p) for p in sorted(files)}
    for row in read_jsonl(data / 'catalog.jsonl') + read_jsonl(work / 'candidates.jsonl'):
        require(hashes[row['path']] == row['sha256'], 'Changed image while packing')
    hashes[relative(v2.CONFIG)] = v2.input_digest(v2.CONFIG)
    manifest = {'created_at': now(), 'training_ready': read(data / 'plan.json')['training_ready'],
                'annotation_mode': release_plan.get('annotation_mode', 'human_reviewed'),
                'data_version': release_plan['data_version'], 'class_targets': release_plan.get('class_targets'),
                'data': relative(data), 'review_work': relative(work), 'files': hashes,
                'uncompressed_bytes': sum(p.stat().st_size for p in files), 'platform': 'Linux; Python 3.14; CUDA PyTorch matching GPU'}
    manifest_path = output.with_suffix('.manifest.json'); write_json(manifest_path, manifest)
    compression = {} if output.suffix == '.tar' else {'compresslevel': 1}
    with tarfile.open(output, 'w' if output.suffix == '.tar' else 'w:gz', **compression) as archive:
        for i, p in enumerate(sorted(files), 1):
            if p in frozen:
                item = archive.gettarinfo(str(p), arcname=relative(p)); item.size = len(frozen[p])
                archive.addfile(item, BytesIO(frozen[p]))
            else:
                archive.add(p, arcname=relative(p), recursive=False)
            if i % 2000 == 0: print('GPU package files:', i, '/', len(files), flush=True)
        config_item=tarfile.TarInfo(relative(v2.CONFIG));config_item.size=len(v2.FROZEN_CONFIG_TEXT.encode())
        archive.addfile(config_item,BytesIO(v2.FROZEN_CONFIG_TEXT.encode()))
        archive.add(manifest_path, arcname='gpu_package_manifest.json')
    return {'package': relative(output), 'sha256': sha256(output), 'files': len(files),
            'bytes': output.stat().st_size, 'training_ready': manifest['training_ready']}


def package_f(base_archive, output):
    """Code-only supplement, matched to the manifest inside the previous kit."""
    base_archive, output = Path(base_archive), local_path(output)
    require(not output.exists(), 'Preserve existing transfer packages')
    with tarfile.open(base_archive) as archive:
        original = archive.extractfile('gpu_package_manifest.json').read()
    baseline = json.loads(original)
    data = ROOT / baseline['data']
    require_ready(data)
    files = ['scripts/hagrid/mixed.py', 'scripts/hagrid/train.py', 'scripts/hagrid/evaluate.py',
             'tests/test_hagrid_mixed.py', 'docs/datasets.md']
    # Dependencies outside this small patch must be exactly the previous kit.
    dependencies = ['scripts/common.py', 'scripts/experiments.py', 'scripts/training.py', 'scripts/metrics.py',
                    'scripts/visualization.py', 'scripts/hagrid/protocol.py', 'scripts/hagrid/prepare.py',
                    'scripts/hagrid/augment.py', 'configs/main_experiment.json', 'configs/hagrid_v2.json',
                    baseline['data'] + '/plan.json', baseline['data'] + '/catalog.jsonl', baseline['data'] + '/audit.json']
    require(all(p in baseline['files'] and v2.input_digest(ROOT / p) == baseline['files'][p] for p in dependencies),
            'Existing code/data differ from the previous GPU package')
    manifest = {'purpose':'HaGRID F only; no photographs or weights',
        'base_manifest_sha256': __import__('hashlib').sha256(original).hexdigest(),
        'base_data': baseline['data'], 'files': {p:sha256(ROOT / p) for p in files},
        'required_files': {p:baseline['files'][p] for p in dependencies}, 'training_variants':['F'], 'jobs':6}
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    with tarfile.open(output, 'w:gz') as archive:
        for p in files: archive.add(ROOT / p, arcname=p, recursive=False)
        item = tarfile.TarInfo('hagrid_f_delta_manifest.json'); item.size = len(payload)
        archive.addfile(item, BytesIO(payload))
    return {'package': relative(output), 'bytes': output.stat().st_size, 'sha256':sha256(output), 'files':files}


def check_f_package():
    import hashlib
    manifest = read(ROOT / 'hagrid_f_delta_manifest.json')
    require(hashlib.sha256((ROOT / 'gpu_package_manifest.json').read_bytes()).hexdigest() ==
            manifest['base_manifest_sha256'], 'Different base GPU package')
    for path, digest in {**manifest['required_files'], **manifest['files']}.items():
        require(v2.input_digest(ROOT / path) == digest, 'Different/missing GPU package file: ' + path)
    result = require_ready(ROOT / manifest['base_data'])
    return {'passed': True, 'base_data': manifest['base_data'], 'training_variants':['F'],
            'records':len(read_jsonl(ROOT / manifest['base_data'] / 'catalog.jsonl')),
            'training_started':False, 'cv_protocol':result['cv_protocol']}


def pseudo_review_server(selection=PSEUDO_SELECTION, port=8766):
    selection = Path(selection)
    checked_selection(selection)
    index = read(selection / 'contacts.json')
    by = {str(r['number']): r for r in index}
    token, lock = secrets.token_urlsafe(24), threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def send(self, value, kind='application/json', status=200):
            payload = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status); self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(payload)))
            self.end_headers(); self.wfile.write(payload)
        def do_GET(self):
            path = urlparse(self.path)
            if path.path == '/': self.send(PSEUDO_HTML.replace('__TOKEN__', token).encode(), 'text/html; charset=utf-8')
            elif path.path == '/queue':
                with lock: visual = visual_decisions(selection)
                self.send([dict(r, visual=visual.get(r['source_id'], {})) for r in index])
            elif path.path == '/asset':
                number = parse_qs(path.query).get('id', [''])[0]
                kind = parse_qs(path.query).get('kind', ['card'])[0]
                if number not in by or kind not in ('card', 'overlay'):
                    self.send({'error': 'Unknown image'}, status=404); return
                self.send((selection / 'contacts' / by[number][kind]).read_bytes(), 'image/jpeg')
            else: self.send({'error': 'Not found'}, status=404)
        def do_POST(self):
            try:
                require(self.path == '/decision' and self.headers.get('X-Review-Token') == token, 'Invalid request')
                size = int(self.headers.get('Content-Length', 0)); require(0 < size < 30000, 'Invalid body size')
                body = json.loads(self.rfile.read(size))
                with lock:
                    result = append_visual(selection, body['ids'], body['action'], body['reviewer'],
                                           visually_reviewed=body.get('visually_reviewed') is True)
                self.send(result)
            except (ValueError, KeyError, TypeError) as error: self.send({'error': str(error)}, status=400)
        def log_message(self, *_): pass
    print(f'Pseudo contact review: http://127.0.0.1:{port} — no BBox drawing', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


PSEUDO_HTML = r'''<!doctype html><meta charset="utf-8"><title>HaGRID — псевдоразметка</title>
<style>body{font:16px system-ui;background:#131820;color:#eee;margin:16px}header{position:sticky;top:0;background:#131820;padding:8px;z-index:2}button,input{font:inherit;padding:8px;margin:4px}#grid{display:grid;grid-template-columns:repeat(3,minmax(280px,1fr));gap:12px}.card{background:#242d38;padding:8px;border:2px solid #576575}.excluded{border-color:#f66;opacity:.5}.viewed{border-color:#4e8}img{width:100%;display:block}small{color:#bcd}#msg{color:#ffb85b}@media(max-width:950px){#grid{grid-template-columns:repeat(2,1fr)}}</style>
<header><b>HaGRID: автоматическая псевдоразметка YOLO, без ручной отрисовки</b><br>
<input id="reviewer" placeholder="Имя проверяющего" onchange="localStorage.reviewer=this.value">
<button onclick="page=Math.max(0,page-1);render()">←</button><button onclick="page++;render()">→</button>
<button onclick="act(visible.map(r=>r.number),'viewed')">Страница просмотрена</button><span id="status"></span><p id="msg"></p>
<small>Откройте фото нажатием на изображение. Справа — увеличенная кисть. «Исключить» убирает фото целиком. Просмотр не меняет происхождение BBox: они остаются автоматическими.</small></header><main id="grid"></main>
<script>const $=id=>document.getElementById(id);let queue=[],page=0,visible=[];$('reviewer').value=localStorage.reviewer||'';
async function load(){queue=await(await fetch('/queue')).json();render()}
function render(){page=Math.max(0,Math.min(page,Math.ceil(queue.length/12)-1));visible=queue.slice(page*12,page*12+12);
$('status').textContent=`Лист ${page+1}/${Math.ceil(queue.length/12)} | всего ${queue.length}, человеком ${queue.filter(r=>r.visual.human_visual_reviewed).length}, ассистентом ${queue.filter(r=>r.visual.assistant_visual_reviewed).length}, исключено ${queue.filter(r=>r.visual.excluded).length}`;
const esc=s=>String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
$('grid').innerHTML=visible.map(r=>`<article class="card ${r.visual.excluded?'excluded':r.visual.visually_reviewed?'viewed':''}"><a href="/asset?id=${r.number}&kind=overlay" target="_blank"><img src="/asset?id=${r.number}&kind=card"></a><button onclick="act([${r.number}],'${r.visual.excluded?'retain':'exclude'}')">${r.visual.excluded?'Вернуть':'Исключить'}</button><button onclick="act([${r.number}],'viewed')">Просмотрено</button><small>ID: ${r.number} | ${r.visual.human_visual_reviewed?'просмотрено человеком':r.visual.assistant_visual_reviewed?'технический просмотр ассистентом':'не проверено визуально'}</small><p><small>${esc(r.visual.exclusion_reason||r.visual.notes)}</small></p></article>`).join('')}
async function act(ids,action){try{const reviewer=$('reviewer').value.trim();if(!reviewer)throw Error('Укажите имя проверяющего');const response=await fetch('/decision',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':'__TOKEN__'},body:JSON.stringify({ids,action,reviewer,visually_reviewed:true})});const result=await response.json();if(!response.ok)throw Error(result.error);$('msg').textContent='Сохранено';await load()}catch(e){$('msg').textContent=e.message}}load();</script>'''


def review_server(work=WORK, port=8765):
    """Single-user loopback editor; per-image checkboxes and append-only decisions."""
    work = Path(work)
    rows = checked_import(work)
    by = {r['source_id']: r for r in rows if r['annotation_status'] == 'pending_human_review'}
    proposals = {r['source_id']: r for r in read_jsonl(work / 'proposals.jsonl')} if (work / 'proposals.jsonl').exists() else {}
    token = secrets.token_urlsafe(24)
    review_lock = threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def send(self, payload, kind='application/json', status=200):
            if not isinstance(payload, bytes): payload = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers(); self.wfile.write(payload)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == '/':
                self.send(REVIEW_HTML.replace('__TOKEN__', token).encode(), 'text/html; charset=utf-8')
            elif parsed.path == '/queue':
                with review_lock: reviewed = decisions(work)
                queue = [dict(r, proposal=proposals.get(sid, {}), review=reviewed.get(sid)) for sid, r in by.items()]
                queue.sort(key=lambda r: (-r['proposal'].get('priority', 100), r['source_id']))
                self.send(queue)
            elif parsed.path == '/image':
                sid = parse_qs(parsed.query).get('id', [''])[0]
                if sid not in by: self.send({'error': 'Unknown candidate'}, status=404); return
                self.send((ROOT / by[sid]['path']).read_bytes(), 'image/jpeg')
            else: self.send({'error': 'Not found'}, status=404)

        def do_POST(self):
            try:
                require(self.path == '/review' and self.headers.get('X-Review-Token') == token, 'Invalid review request')
                size = int(self.headers.get('Content-Length', '0'))
                require(0 < size < 100000, 'Invalid review size')
                review = json.loads(self.rfile.read(size))
                row = by[review['source_id']]
                review.update(image_sha256=row['sha256'], reviewed_at=now(), review_kind='human_visual')
                validate_review(row, review)
                with review_lock:
                    with (work / 'reviews.jsonl').open('a', encoding='utf-8') as out:
                        out.write(json.dumps(review, ensure_ascii=False) + '\n'); out.flush(); os.fsync(out.fileno())
                self.send({'saved': True})
            except (ValueError, KeyError, TypeError) as error:
                self.send({'error': str(error)}, status=400)

        def log_message(self, *_):
            pass
    print(f'Human review: http://127.0.0.1:{port} (Ctrl+C to stop)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


REVIEW_HTML = r'''<!doctype html><meta charset="utf-8"><title>HaGRID — проверка генерации</title>
<style>body{font:15px system-ui;margin:16px;background:#15191e;color:#eee}button,input,textarea,select{font:inherit;margin:4px;padding:7px}main{display:flex;gap:20px}canvas{max-width:61vw;max-height:68vh;width:auto;height:auto;touch-action:none;border:1px solid #687}aside{width:480px;max-width:35vw}label{display:block}textarea{width:95%;height:100px}pre{max-height:100px;overflow:auto;font-size:12px}#msg{color:#ffcb66}small{color:#b9c9d6}.actions{position:sticky;bottom:0;background:#15191e;padding:5px}@media(max-width:850px){main{display:block}aside{max-width:95vw;width:auto}canvas{max-width:93vw;max-height:60vh}}</style>
<h2>Проверка синтетики HaGRID — предложения модели НЕ подтверждены</h2>
<input id="reviewer" placeholder="Ваше имя" onchange="localStorage.reviewer=this.value">
<select id="filter" onchange="render()"><option value="pending">Ожидают проверки</option><option value="all">Все / изменить решение</option><option value="accepted">Принятые</option><option value="rejected">Отклонённые</option></select>
<button onclick="prev()">←</button><button onclick="next()">Пропустить →</button><span id="count"></span>
<main><div><canvas id="canvas" width="768" height="768"></canvas><p><small>Потяните мышью: добавить рамку выбранного класса. Выделить рамку: строка JSON. Исправление: JSON xywh (0…1), удалить: кнопка. Можно добавить несколько рук.</small></p></div>
<aside><h3 id="title"></h3><div id="meta"></div><pre id="flags"></pre>
<select id="cls"><option>like</option><option>dislike</option><option>palm</option><option>fist</option></select><button onclick="boxes=[];sync()">Удалить все рамки</button>
<textarea id="boxes" oninput="edit()"></textarea><small>Формат: [{"label":"like","bbox":[x,y,w,h]}]. Рамки заданы на выходном фото, не на родителе.</small>
<div id="checks"></div><button onclick="confirmChecks()">Подтверждаю все 5 проверок [V]</button><textarea id="notes" placeholder="Причина отклонения / замечания" style="height:35px"></textarea>
<div class="actions"><button onclick="save('accepted')">Принять [A]</button><button onclick="save('rejected')">Отклонить [R]</button><span id="msg"></span></div></aside></main>
<script>
const $=id=>document.getElementById(id);let queue=[],active=[],idx=0,row,boxes=[],img=new Image(),start;
$('reviewer').value=localStorage.reviewer||'';
const flags=['gesture_valid','anatomy_valid','all_hands_reviewed','bbox_reviewed','artifacts_checked'];
const titles=['Жест соответствует ожидаемому классу','Анатомия и пальцы корректны','Все руки проверены, нет лишних/отсутствующих кистей','Все рамки и классы проверены','Нет серьёзных артефактов'];
flags.forEach((f,i)=>$('checks').innerHTML+=`<label><input type="checkbox" id="${f}">${titles[i]}</label>`);
async function load(){queue=await(await fetch('/queue')).json();render()}
function render(){const f=$('filter').value;active=queue.filter(r=>f==='all'||(f==='pending'?!r.review:r.review?.status===f));idx=Math.min(idx,active.length-1);row=active[idx];$('count').textContent=`${idx+1}/${active.length}; проверено ${queue.filter(r=>r.review).length}/${queue.length}`;
if(!row){$('title').textContent='Нет фотографий в этом фильтре';return}
$('title').textContent=row.candidate_id+' — '+row.label;$('cls').value=row.label;
$('meta').textContent=`Родитель: ${row.parent_source_id}; CV fold: ${row.parent_cv_validation_fold}`;
$('flags').textContent=JSON.stringify({flags:row.proposal.flags,predicted:row.proposal.predicted_classes,confidence:row.proposal.confidence},null,2);
const r=row.review||row.proposal;boxes=(r.bboxes||[]).map((b,i)=>({label:r.labels[i],bbox:b}));
flags.forEach(f=>$(f).checked=row.review?.[f]===true);$('notes').value=row.review?.notes||'';$('msg').textContent='';
img.onload=()=>{canvas.width=img.width;canvas.height=img.height;sync()};img.src='/image?id='+encodeURIComponent(row.source_id)}
function paint(){let c=canvas.getContext('2d');c.drawImage(img,0,0);boxes.forEach((b,i)=>{let[x,y,w,h]=b.bbox;c.strokeStyle='#48ff65';c.lineWidth=3;c.strokeRect(x*canvas.width,y*canvas.height,w*canvas.width,h*canvas.height);c.fillStyle='#48ff65';c.font='20px sans-serif';c.fillText(i+': '+b.label,x*canvas.width,y*canvas.height-4)})}
function sync(){$('boxes').value=JSON.stringify(boxes,null,2);paint()}
function edit(){try{boxes=JSON.parse($('boxes').value);paint();$('msg').textContent=''}catch(e){$('msg').textContent='Исправьте JSON рамок'}}
function pos(e){let r=canvas.getBoundingClientRect();return[Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))]}
canvas.onpointerdown=e=>{start=pos(e);canvas.setPointerCapture(e.pointerId)};
canvas.onpointerup=e=>{if(!start)return;let p=pos(e),x=Math.min(start[0],p[0]),y=Math.min(start[1],p[1]),w=Math.abs(p[0]-start[0]),h=Math.abs(p[1]-start[1]);if(w>.001&&h>.001)boxes.push({label:$('cls').value,bbox:[x,y,w,h]});start=null;sync()};
function next(){if(idx<active.length-1)idx++;render()}function prev(){idx=Math.max(0,idx-1);render()}
function confirmChecks(){flags.forEach(f=>$(f).checked=true)}
async function save(status){if(!row)return;try{boxes=JSON.parse($('boxes').value);const data={source_id:row.source_id,status,reviewer:$('reviewer').value,labels:boxes.map(b=>b.label),bboxes:boxes.map(b=>b.bbox),notes:$('notes').value};flags.forEach(f=>data[f]=$(f).checked);
let response=await fetch('/review',{method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':'__TOKEN__'},body:JSON.stringify(data)}),body=await response.json();if(!response.ok)throw Error(body.error);row.review=data;if($('filter').value!=='pending')idx++;render()}catch(e){$('msg').textContent=e.message}}
document.onkeydown=e=>{if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(e.key.toLowerCase()==='v')confirmChecks();if(e.key.toLowerCase()==='a')save('accepted');if(e.key.toLowerCase()==='r')save('rejected');if(e.key==='ArrowRight')next();if(e.key==='ArrowLeft')prev()};load();
</script>'''


def validation_results(series):
    """Read completed histories without requiring or touching Test."""
    import pandas as pd
    from scripts.hagrid.train import completed
    series = Path(series)
    manifest = completed(series, finals_only=True)
    epochs, classes, costs = [], [], []
    for job in manifest['jobs']:
        if job['fold'] is not None:
            continue
        history = read(series / job['name'] / 'history.json')
        for entry in history['epochs']:
            ap = np.asarray(entry['class_ap'])
            epochs.append(dict(variant=job['variant'], epoch=entry['epoch'],
                map50=ap[:, 0].mean(), map50_95=ap.mean(), **entry['loss'],
                **{k: v for k, v in entry['metrics'].items() if k.startswith('val/')}))
        for label, ap in zip(CLASSES, np.asarray(history['epochs'][-1]['class_ap'])):
            classes.append(dict(variant=job['variant'], **{'class':label}, ap50=ap[0], ap50_95=ap.mean()))
        costs.append(dict(variant=job['variant'], train_seconds=sum(e['train_seconds'] for e in history['epochs']),
            validation_seconds=sum(e['validation_seconds'] for e in history['epochs']),
            process_seconds=history['process_seconds'], optimizer_updates=history['epochs'][-1]['optimizer_updates']))
    return pd.DataFrame(epochs), pd.DataFrame(classes), pd.DataFrame(costs)


def import_trained_f(archive, output, data=None):
    """Validate an incoming F tar in isolation; never overwrite a local series."""
    import tempfile
    from scripts.hagrid import train
    data = Path(data or ROOT / '.local/repeats/hagrid_v2_pseudo_F').resolve()
    output = local_path(output)
    require(not output.exists(), 'Import destination already exists')
    local_plan = read(data / 'plan.json')
    require(local_plan.get('training_variants') == ['F'], 'Expected frozen F plan')
    with tempfile.TemporaryDirectory(prefix='hagrid_import_') as temporary:
        staging = Path(temporary)
        seen = set()
        with tarfile.open(archive, 'r:*') as tar:
            members = tar.getmembers()
            require(len(members) <= 50000 and sum(m.size for m in members) <= 16 * 1024**3, 'Archive exceeds limits')
            for member in members:
                name = PurePosixPath(member.name)
                require(member.name and '\\' not in member.name and ':' not in member.name and
                        not name.is_absolute() and '..' not in name.parts, 'Unsafe archive path')
                require(name.as_posix() not in seen, 'Duplicate archive path')
                seen.add(name.as_posix())
                if member.issym():
                    # Archived GPU image links are never materialized or followed.
                    require('shared/images/' in name.as_posix(), 'Unexpected archive symlink')
                    continue
                require(member.isfile() or member.isdir(), 'Unsupported archive member')
                target = staging.joinpath(*name.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open('wb') as destination:
                        shutil.copyfileobj(source, destination)
        manifests = list(staging.rglob('series.json'))
        require(len(manifests) == 1, 'Expected exactly one trained series')
        incoming = manifests[0].parent
        manifest = read(manifests[0])
        plans = [p for p in staging.rglob('plan.json') if read(p) == local_plan]
        require(len(plans) == 1, 'Received plan differs from frozen local F plan')
        expected = [{'variant':'F','fold':fold,'name':f'F_cv{fold}' if fold else 'F_final'} for fold in [None,1,2,3,4,5]]
        require(manifest['dataset'] == 'hagrid' and manifest['jobs'] == expected, 'Expected six F jobs')
        cfg = manifest['configuration']
        require(cfg == train.configuration(), 'Unexpected F configuration')
        require(cfg['epochs'] == 40, 'Expected forty epochs')
        import hashlib
        digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        require(digest == manifest['configuration_sha256'], 'Configuration hash mismatch')
        require(manifest['data_identity'] == train.data_identity(data), 'Dataset identity mismatch')
        require(manifest.get('group_registry_sha256') == local_plan['group_registry_sha256'], 'Group registry mismatch')
        require(read(incoming/'initial_final.json')['initial_state_sha256'] ==
                local_plan['f_extension']['initial_state_sha256'], 'Initial state mismatch')
        for job in expected:
            folder = incoming/job['name']; receipt = read(folder/'training.json'); history = read(folder/'history.json')
            require(receipt['status'] == history['status'] == 'completed', 'Incomplete training')
            require(receipt['variant'] == 'F' and receipt['fold'] == job['fold'], 'Job identity mismatch')
            require(receipt['configuration_sha256'] == digest, 'Job configuration mismatch')
            train.validate_imported_history(history, job, cfg, local_plan)
            checkpoint = PurePosixPath(receipt['checkpoint'])
            require(not checkpoint.is_absolute() and '..' not in checkpoint.parts, 'Unsafe checkpoint path')
            require(sha256(folder/checkpoint) == receipt['checkpoint_sha256'] and
                    sha256(folder/'history.json') == receipt['history_sha256'], 'Result hash mismatch')
        # Preserve the exact received metadata before rebasing a new working copy.
        original = incoming/'received_metadata'
        require(not original.exists(), 'Reserved metadata directory exists')
        original.mkdir()
        shutil.copy2(manifests[0], original/'series.json')
        shutil.copy2(plans[0], original/'plan.json')
        manifest['data_dir'] = str(data)
        write_json(manifests[0], manifest)
        # Evaluation reconstructs its own image links; GPU runtime links are unnecessary.
        if (incoming/'shared').exists():
            shutil.rmtree(incoming/'shared')
        train.completed(incoming)
        output.parent.mkdir(parents=True, exist_ok=True)
        # No partial destination if the final copy fails.
        publish = output.with_name(output.name + '.importing')
        require(not publish.exists(), 'Import staging destination already exists')
        try:
            shutil.copytree(incoming, publish)
            train.completed(publish)
            publish.rename(output)
        finally:
            if publish.exists(): shutil.rmtree(publish)
    return {'series':relative(output), 'jobs':6, 'training_performed':False}


def combine_series(ae, f, output, repeats=2000):
    """Recompute paired A–F bootstrap from compatible exact validator records."""
    import pandas as pd
    from scripts.hagrid import train, evaluate
    ae, f, output = Path(ae), Path(f), local_path(output)
    require(not output.exists(), 'Combined destination already exists')
    manifests = [train.completed(ae, finals_only=True), train.completed(f)]
    require(manifests[0]['configuration'] == manifests[1]['configuration'], 'Evaluation configurations differ')
    require(manifests[0].get('group_registry_sha256') == manifests[1].get('group_registry_sha256'), 'Group registries differ')
    profiles = [evaluate.evaluation_profile(series, manifest, variants)
                for series, manifest, variants in zip([ae, f], manifests, [list('ABCDE'), ['F']])]
    require(profiles[0] == profiles[1], 'Evaluation protocols differ')
    models, summaries, frames = {}, {}, {}
    reference_truth = None
    reference_statistics = None
    conditions = None
    for series, manifest, expected in zip([ae,f], manifests, [list('ABCDE'),['F']]):
        variants = [j['variant'] for j in manifest['jobs'] if j['fold'] is None]
        require(variants == expected, 'Unexpected series variants')
        receipt = read(series/'test/evaluation_receipt.json')
        require(receipt['protocol_frozen_before_test'] == manifest['configuration_sha256'], 'Evaluation protocol mismatch')
        summary = read(series/'test/metrics.json')
        require(list(summary) == profiles[0]['conditions'], 'Evaluation protocol conditions differ')
        if conditions is None: conditions = set(summary)
        require(set(summary) == conditions, 'Robustness conditions differ')
        for condition, results in summary.items():
            require(list(results) == expected, 'Incomplete evaluated variants')
            for variant in expected:
                folder = series/'test'/f'{condition}_{variant}'
                truth = read(folder/'ground_truth.json')
                require([row['source_id'] for row in truth['rows']] == profiles[0]['test_ids'],
                        'Test objects/order differ from evaluation protocol')
                if reference_truth is None: reference_truth = truth
                require(truth == reference_truth, 'Test objects/order/groups/classes/boxes differ')
                require(read(folder/'result.json')['ap_basis'] == 'validator_tp_masks_before_clipping', 'Incompatible AP basis')
            summaries.setdefault(condition, {}).update(results)
        for variant in expected:
            statistics_path = series/'test'/f'clean_{variant}'/'ap_statistics.npz'
            with np.load(statistics_path, allow_pickle=False) as statistics:
                identity = {k:statistics[k].copy() for k in ['source_ids','groups','target_offsets','target_cls']}
            if reference_statistics is None: reference_statistics = identity
            require(all(np.array_equal(identity[k], reference_statistics[k]) for k in identity),
                    'AP object order/groups/target classes differ')
            models[variant] = evaluate.load_ap_groups(statistics_path)
        for name in ['cv_runs','final_validation','epoch_metrics','computational_costs','per_class','ap_reconstruction','robustness','test_models']:
            path = series/'analysis'/(name+'.csv')
            require(path.exists(), 'Run refresh before combining')
            frames.setdefault(name, []).append(pd.read_csv(path))
    keys, draws, scores = evaluate.bootstrap_selected_ap(models, repeats, manifests[0]['configuration']['seed'])
    points = {v:summaries['clean'][v]['map50_95'] for v in models}
    intervals = evaluate.paired_intervals(pd.DataFrame(scores, columns=list(models)), points)
    # All compatibility checks precede writing. CV remains F-only, with no A–E substitution.
    output.mkdir(parents=True)
    for name, parts in frames.items(): pd.concat(parts, ignore_index=True).to_csv(output/(name+'.csv'), index=False)
    pd.DataFrame(scores, columns=list(models)).to_csv(output/'bootstrap_replicates.csv', index=False)
    intervals.to_csv(output/'bootstrap_intervals.csv', index=False)
    np.savez_compressed(output/'bootstrap_samples.npz', groups=np.asarray(keys), draws=draws)
    write_json(output/'analysis.json', {'dataset':'hagrid', 'sources':[str(ae.resolve()),str(f.resolve())],
        'repeats':repeats, 'cv_available':['F'], 'ap_basis':'validator_tp_masks', 'data_version':manifests[0].get('data_version')})
    return {'analysis':relative(output), 'cv_available':['F']}


def save_public_bootstrap(path, variants, scores):
    """Write portable string labels and unchanged numerical bootstrap replicates."""
    labels = np.asarray(list(variants), dtype=str)
    scores = np.asarray(scores)
    require(labels.ndim == 1 and len(labels) == len(set(labels)), 'Invalid bootstrap variants')
    require(scores.ndim == 2 and scores.shape[1] == len(labels) and
            scores.dtype.kind in 'fi' and np.isfinite(scores).all(), 'Invalid bootstrap scores')
    np.savez_compressed(path, variants=labels, scores=scores)


def publish_current(analysis, ae, f):
    """Two compact public artifacts; full evaluation exports remain local."""
    import pandas as pd
    analysis, ae, f = Path(analysis), Path(ae), Path(f)
    identity = read(analysis/'analysis.json')
    require(identity['cv_available'] == ['F'], 'Expected verified current A–F analysis')
    require(identity['sources'] == [str(ae.resolve()),str(f.resolve())], 'Public export sources differ from combined analysis')
    names = ['test_models','final_validation','cv_runs','epoch_metrics','computational_costs',
             'per_class','ap_reconstruction','robustness','bootstrap_intervals']
    tables = {name:json.loads(pd.read_csv(analysis/(name+'.csv')).to_json(orient='records',double_precision=15)) for name in names}
    histories, validation, class_results, checkpoints = [], [], [], {}
    for series in [ae,f]:
        manifest = read(series/'series.json')
        for job in manifest['jobs']:
            path = series/job['name']/'history.json'
            if not path.exists(): continue  # No fabricated A–E CV.
            h = read(path)
            if job['fold'] is None:
                last=h['epochs'][-1];ap=np.asarray(last['class_ap'])
                validation.append(dict(variant=job['variant'],map50=ap[:,0].mean(),map50_95=ap.mean(),
                    precision=last['metrics']['metrics/precision(B)'],recall=last['metrics']['metrics/recall(B)'],
                    best_epoch=max(h['epochs'],key=lambda e:np.asarray(e['class_ap']).mean())['epoch'],last_epoch=last['epoch']))
                for cls, values in zip(CLASSES,ap):
                    class_results.append(dict(variant=job['variant'],**{'class':cls},ap50=values[0],ap50_95=values.mean()))
                checkpoints[job['variant']] = read(series/job['name']/'training.json')['checkpoint_sha256']
            if job['fold'] is not None:
                for cls, values in zip(CLASSES,np.asarray(h['epochs'][-1]['class_ap'])):
                    class_results.append(dict(variant=job['variant'],condition='cv',fold=job['fold'],
                        **{'class':cls},ap50=values[0],ap50_95=values.mean()))
            for e in h['epochs']:
                ap=np.asarray(e['class_ap'])
                histories.append(dict(run=job['name'],variant=job['variant'],fold=job['fold'],epoch=e['epoch'],
                    map50=ap[:,0].mean(),map50_95=ap.mean(),**e['loss'],**e['metrics']))
        for condition, results in read(series/'test/metrics.json').items():
            for variant in results:
                ap=read(series/'test'/f'{condition}_{variant}'/'class_ap.json')
                for cls,a50,a95 in zip(ap['class_ids'],ap['ap50'],ap['ap50_95']):
                    class_results.append(dict(variant=variant,condition=condition,**{'class':CLASSES[cls]},ap50=a50,ap50_95=a95))
    truth=read(ae/'test/clean_A/ground_truth.json')['rows']
    # One deterministic correctly detected and missed example per class where available.
    a_predictions={r['source_id']:r for r in read_jsonl(ae/'test/clean_A/predictions.jsonl')}
    from scripts.metrics import detection_counts
    chosen=[]
    for label in CLASSES:
        for correct in [True,False]:
            row=next((r for r in truth if label in r['labels'] and
                      (detection_counts(r,a_predictions[r['source_id']])[0][0]>0)==correct),None)
            if row and row['source_id'] not in chosen:chosen.append(row['source_id'])
    examples={'truth':[r for r in truth if r['source_id'] in chosen],'predictions':{}}
    import base64
    def preview(row, path):
        with Image.open(path) as image:
            image=ImageOps.exif_transpose(image).convert('RGB');image.thumbnail((512,512))
            buffer=BytesIO();image.save(buffer,format='JPEG',quality=85)
        return dict(row,preview_jpeg_base64=base64.b64encode(buffer.getvalue()).decode('ascii'))
    examples['truth']=[preview(row,ROOT/row['path']) for row in examples['truth']]
    distorted={'condition':'gaussian_0.05','truth':[], 'predictions':{}}
    for row in examples['truth'][:2]:
        path=ae/'test_runtime/gaussian_0.05/images'/(ex.safe_name(row['source_id'])+'.png')
        distorted['truth'].append(preview(row,path))
    for variant,series in [('A',ae),('F',f)]:
        distorted['predictions'][variant]=[row for row in read_jsonl(series/'test'/f'gaussian_0.05_{variant}'/'predictions.jsonl')
            if row['source_id'] in {r['source_id'] for r in distorted['truth']}]
    confusion={}
    for v in 'ABCDEF':
        source=f if v=='F' else ae
        examples['predictions'][v]=[r for r in read_jsonl(source/'test'/f'clean_{v}'/'predictions.jsonl') if r['source_id'] in chosen]
        confusion[v]=read(source/'test'/f'clean_{v}'/'detection_metrics.json')['confusion_matrix']
    with np.load(analysis/'bootstrap_samples.npz',allow_pickle=False) as b: groups=len(b['groups'])
    archive = ROOT/'.local/repeats/hagrid_F_trained_results.tar.gz'
    replicates=pd.read_csv(analysis/'bootstrap_replicates.csv')
    tables['absolute_intervals']=[{'variant':v,'ci95_low':float(replicates[v].quantile(.025)), 'ci95_high':float(replicates[v].quantile(.975))} for v in 'ABCDEF']
    from scripts.hagrid.evaluate import evaluation_metadata
    configuration = read(ae/'series.json')['configuration']
    payload={'dataset':'hagrid','series':'current_AF','schema_version':1,'configuration':configuration,
        'evaluation':evaluation_metadata(ae, configuration),
        'cv_available':['F'],'test_size':len(truth),'validation_size':610,
        'source_identity':{relative(series):{'manifest_sha256':sha256(series/'series.json'), 'data_identity':read(series/'series.json')['data_identity']} for series in [ae,f]},
        'train_sizes':dict(zip('ABCDEF',[2775,2975,6775,6975,2975,3175])),
        'tables':tables,'validation':validation,'histories':histories,'class_results':class_results,
        'confusion_matrices':confusion,'examples':examples,'distorted_examples':distorted,'checkpoint_sha256':checkpoints,
        'bootstrap':{'repeats':identity['repeats'],'seed':SEED,'groups':groups,'unit':'canonical CV group'},
        'archive':{'path':relative(archive),'bytes':archive.stat().st_size,'sha256':sha256(archive)}}
    target=ROOT/'results/hagrid/metadata/current_results.json'
    require(not target.exists(), 'Current public results already exist; inspect before replacing')
    require(not (ROOT/'results/hagrid/statistics/current_bootstrap.npz').exists(), 'Current bootstrap already exists')
    write_json(target,payload)
    repeats=pd.read_csv(analysis/'bootstrap_replicates.csv')
    save_public_bootstrap(ROOT/'results/hagrid/statistics/current_bootstrap.npz', repeats.columns, repeats.to_numpy())
    return {'results':relative(target),'models':6,'cv_models':5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['import', 'infer', 'review', 'build', 'check', 'reuse',
                                         'train-final', 'train-cv', 'evaluate', 'refresh', 'quality', 'package',
                                         'pseudo-prepare', 'pseudo-review', 'pseudo-exclude', 'pseudo-build', 'pseudo-seal',
                                         'prepare-f', 'completed', 'package-f', 'check-f-package', 'import-trained', 'combine', 'publish-current'])
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--ae-series', type=Path)
    parser.add_argument('--clean-only', action='store_true')
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--base', type=Path, default=v2.DEFAULT)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--archives', type=Path, nargs='+')
    parser.add_argument('--prior-work', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--series', type=Path, default=ROOT / '.local/repeats/hagrid_v2_mixed_runs')
    parser.add_argument('--device', default='0')
    parser.add_argument('--finals-only', action='store_true')
    parser.add_argument('--variants', nargs='+', choices=list('ABCDEF'))
    parser.add_argument('--dry-run', action='store_true', help='Validate and prepare the series without loading/training a model')
    parser.add_argument('--package-output', type=Path)
    parser.add_argument('--base-package', type=Path, default=ROOT / '.local/repeats/hagrid_pseudo_ready_gpu.tar')
    parser.add_argument('--reference-series', type=Path)
    parser.add_argument('--selection', type=Path, default=PSEUDO_SELECTION)
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--exclude-ids', nargs='+')
    parser.add_argument('--reviewer', default='user_requested_ID_exclusion')
    args = parser.parse_args()
    if args.action == 'publish-current':
        require(args.ae_series is not None, 'Supply --ae-series')
        result = publish_current(args.output, args.ae_series, args.series)
    elif args.action == 'import-trained':
        require(args.archive is not None, 'Supply --archive')
        result = import_trained_f(args.archive, args.series, args.output)
    elif args.action == 'combine':
        require(args.ae_series is not None, 'Supply --ae-series')
        result = combine_series(args.ae_series, args.series, args.output)
    elif args.action == 'import':
        result = import_archives(args.archives or sorted((args.base / 'incoming').glob('*.zip')), args.work, args.base, args.prior_work)
    elif args.action == 'infer': result = infer(args.work, args.checkpoint, args.threads)
    elif args.action == 'build': result = build(args.work, args.output)
    elif args.action == 'check': result = check(args.output)
    elif args.action == 'reuse': result = reuse_report(args.output)
    elif args.action in ('train-final', 'train-cv'):
        result = run_jobs(args.output, args.series, args.device, 'final' if args.action == 'train-final' else 'cv', args.variants, args.dry_run)
    elif args.action == 'prepare-f': result = prepare_f(args.base, args.output, args.reference_series)
    elif args.action == 'completed':
        from scripts.hagrid.train import completed
        manifest = completed(args.series, finals_only=args.finals_only)
        result = {'completed': True, 'jobs': [j for j in manifest['jobs'] if not args.finals_only or j['fold'] is None]}
    elif args.action == 'evaluate':
        from scripts.hagrid.evaluate import evaluate_finals
        evaluate_finals(args.series, noise=not args.clean_only, device=args.device, finals_only=args.finals_only)
        result = refresh(args.series, finals_only=args.finals_only, analyse=False)
    elif args.action == 'refresh': result = refresh(args.series, args.finals_only)
    elif args.action == 'quality': result = quality_update(args.output, args.device)
    elif args.action == 'package': result = package(args.output, args.work, args.package_output)
    elif args.action == 'package-f':
        require(args.package_output, 'Supply --package-output for the F supplement')
        result = package_f(args.base_package, args.package_output)
    elif args.action == 'check-f-package': result = check_f_package()
    elif args.action == 'pseudo-prepare': result = pseudo_prepare(args.work, args.selection, args.confidence)
    elif args.action == 'pseudo-review': return pseudo_review_server(args.selection, args.port if args.port != 8765 else 8766)
    elif args.action == 'pseudo-exclude':
        require(args.exclude_ids, 'Supply --exclude-ids (numbers, candidate IDs or source IDs)')
        result = append_visual(args.selection, args.exclude_ids, 'exclude', args.reviewer, visually_reviewed=False)
    elif args.action == 'pseudo-build':
        result = build(args.work, args.output if args.output != DEFAULT else PSEUDO_DATA, pseudo_selection=args.selection)
    elif args.action == 'pseudo-seal': result = finalize_pseudo_protocol(args.output)
    else: return review_server(args.work, args.port)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
