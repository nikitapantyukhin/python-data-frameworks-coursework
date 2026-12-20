"""Versioned HaGRID inputs, reviewed dependency links and source-only SDXL bundles.

No training, diffusion, network access or writes to existing datasets. Run with
``python -B -m scripts.hagrid.protocol prepare``; use a new --output per revision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image, ImageOps

from scripts.common import ROOT, CLASSES, read, read_jsonl, require, sha256, write_json, write_jsonl, new_run_directory
from scripts import experiments as ex
from scripts.hagrid.prepare import build_manual_annotations, image_dhash
from scripts.hagrid.augment import pixel_hash, small_rgb, add_hash, near_candidates, close_image

VERSION = 'hagrid_v2'
CONFIG = ROOT / 'configs/hagrid_v2.json'  # Logical input name retained by frozen manifests.
FROZEN_CONFIG_TEXT = '''{
  "version": "hagrid_v2",
  "seed": 20261213,
  "output": ".local/repeats/hagrid_v2",
  "catalog": "data/processed/experiments/hagrid/catalog.jsonl",
  "plan": "data/processed/experiments/hagrid/plan.json",
  "main_split_policy": "preserve_original_assignments",
  "pixel_hash_space": "RGB_after_EXIF_transpose_with_dimensions",
  "near_duplicate_hamming": 4,
  "near_duplicate_rgb_mae": 0.06,
  "review_hamming": 8,
  "review_rgb_mae": 0.10,
  "conventional_per_class_method": 125,
  "generative_per_class": 750,
  "generative_model": "stabilityai/stable-diffusion-xl-base-1.0",
  "strength": 0.65,
  "reviewed_pairs": [
    {
      "members": [
        ["hagrid:dislike/bb12179e-fd43-462c-809d-cde6bd621410", "52d2db581091026af44966f385e40f0b2d9691d8c9bc2c71659a13ef16e80202"],
        ["hagrid:fist/1803c43d-c3d5-425b-9529-da7d050ecfd2", "6edf99f0e46256ff438305d23cbea36fac7abd16898f42de001d74f96d692cac"]
      ],
      "decision": "merge_capture_session",
      "reviewer": "assistant_technical_scene_review",
      "independent_human_review": false,
      "evidence": "Matching printed garment, framing, curtain and window geometry, room and camera position; different hand gesture. Not a match based solely on background or facial identity."
    },
    {
      "members": [
        ["hagrid:dislike/c90814db-98fb-4090-a398-e8143ac1382f", "9415c756b19c2ae38fae6a36135689d2a48468a32e0619e83135dc8185626e7d"],
        ["hagrid:fist/c0a78db1-b5c0-4b50-927c-422d19d3e357", "1aa26a3735f6fc062a3d3d04d508b91ec3cbaadd2387c776e38585b08ead6f2e"]
      ],
      "decision": "unrelated",
      "reviewer": "assistant_technical_scene_review",
      "evidence": "Different subjects, garments, room geometry and camera framing; coarse perceptual similarity is insufficient."
    },
    {
      "members": [
        ["hagrid:dislike/87408d15-b8e3-401f-9189-9a65fbec9f3c", "6eccedc1128ab06d58eb28cf3b35e8383c66727061c7905aff385f440748a568"],
        ["hagrid:like/0d2a37e4-d198-4ee7-a614-b027e8485fc1", "f028c940906a7fcda6bc3788a5ec8ce47e3329e378c2a9f3aafc4ffe8f6b7e74"]
      ],
      "decision": "unrelated",
      "reviewer": "assistant_technical_scene_review",
      "evidence": "Different garments, room decorations and framing; similar pale background does not establish a dependency."
    }
  ],
  "sdxl_inputs": [
    ".local/repeats/hagrid_sdxl_bulk_sources_v1/hagrid_sdxl_bulk_sources_v1.tar.gz",
    ".local/repeats/hagrid_sdxl_sources_by_class_v1/hagrid_sdxl_like.tar.gz",
    ".local/repeats/hagrid_sdxl_sources_by_class_v1/hagrid_sdxl_dislike.tar.gz",
    ".local/repeats/hagrid_sdxl_sources_by_class_v1/hagrid_sdxl_palm.tar.gz",
    ".local/repeats/hagrid_sdxl_sources_by_class_v1/hagrid_sdxl_fist.tar.gz"
  ],
  "comparison": {
    "primary": "40 fixed epochs, final epoch, identical model/seed/optimizer",
    "secondary": "separate fixed optimizer-update budget; never select checkpoints using Test",
    "suggested_update_budgets": [5560, 6960],
    "replication_seeds": [20261213, 20261214, 20261215],
    "ablations": ["original", "original_plus_1000_conventional", "original_plus_4000_conventional", "original_plus_1000_conventional_plus_3000_generative"],
    "status": "proposed_not_executed"
  }
}
'''


def configuration():
    """Read exact archived bytes; planned quotas do not describe the final mixed corpus.

    The logical CONFIG path and byte digest remain valid after its standalone copy
    was removed. Whitespace in FROZEN_CONFIG_TEXT is part of the frozen identity.
    """
    if CONFIG.exists():
        require(sha256(CONFIG) == hashlib.sha256(FROZEN_CONFIG_TEXT.encode()).hexdigest(), 'Archived config bytes changed')
    return json.loads(FROZEN_CONFIG_TEXT)


def input_digest(path):
    """Historical manifests retain their original config identifier and byte hash."""
    if Path(path).resolve() == CONFIG.resolve() and not Path(path).exists():
        return hashlib.sha256(FROZEN_CONFIG_TEXT.encode()).hexdigest()
    return sha256(path)

DEFAULT = ROOT / '.local/repeats/hagrid_v2'
METHODS = ('geometric', 'photometric', 'generative')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inspect_image(row):
    """One EXIF coordinate convention for dimensions, pixels and thumbnails."""
    path = ROOT / row['path']
    require(sha256(path) == row['sha256'], 'Changed image: ' + row['source_id'])
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
        image.load()
        require(image.size == (row['width'], row['height']), 'EXIF dimensions: ' + row['source_id'])
        pixels, thumb = pixel_hash(image), small_rgb(image)
    return pixels, f'{image_dhash(path):016x}', thumb


def reviewed_groups(rows, decisions):
    """Merge only hash-bound, explicitly reviewed links. Never merge by MAE alone."""
    rows = deepcopy(rows)
    by_id = {r['source_id']: r for r in rows}
    real = [r for r in rows if r['source'] != 'synthetic']
    parent = {r['cv_group_id']: r['cv_group_id'] for r in real}
    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for decision in decisions:
        members = [by_id[sid] for sid, _ in decision['members']]
        require(all(r['sha256'] == h for r, (_, h) in zip(members, decision['members'])), 'Reviewed image changed')
        require(all(r['source'] != 'synthetic' for r in members), 'Review original capture dependencies')
        require(decision['decision'] in ('merge_capture_session', 'unrelated'), 'Unresolved review decision')
        if decision['decision'] != 'merge_capture_session':
            continue
        require(len({r['split'] for r in members}) == 1, 'Reviewed link crosses main splits; explicit split adjudication required')
        keys = sorted({root(r['cv_group_id']) for r in members})
        for key in keys[1:]:
            parent[key] = keys[0]
    components = defaultdict(list)
    for row in real:
        components[root(row['cv_group_id'])].append(row)
    for values in components.values():
        old = {r['cv_group_id'] for r in values}
        if len(old) == 1:
            continue
        require(len({r['split'] for r in values}) == 1, 'Transitive link crosses main splits')
        key = hashlib.sha256('\n'.join(sorted(r['source_id'] for r in values)).encode()).hexdigest()[:24]
        for row in values:
            row['legacy_group_id'], row['legacy_cv_group_id'] = row['group_id'], row['cv_group_id']
            row['group_id'], row['cv_group_id'] = 'hagrid-group:' + key, 'cv:' + key
    for row in rows:
        if row['source'] == 'synthetic':
            p = by_id[row['parent_source_id']]
            for field in ('group_id', 'cv_group_id', 'user_id'):
                if row.get(field) != p.get(field):
                    row['legacy_' + field] = row.get(field)
                row[field] = p.get(field)
    return rows


def select_conventional(rows, seed, per_cell=125):
    """Exact class×method quotas; only saved Original Train descendants enter."""
    eligible = [r for r in rows if r['source'] == 'synthetic' and r['split'] == 'train' and r['method'] in METHODS[:2]]
    cells = {(c, m): [] for c in CLASSES for m in METHODS[:2]}
    for row in eligible:
        cells[row['label'], row['method']].append(row)
    require(all(len(v) >= per_cell for v in cells.values()), 'Insufficient conventional quota')
    return sorted([r for values in cells.values()
                   for r in sorted(values, key=lambda x: digest([seed, x['source_id']]))[:per_cell]],
                  key=lambda r: r['source_id'])


def control_rows(rows, size, seed, ready):
    if not ready:
        return ex.select_control(rows, size, CLASSES, METHODS[:2], seed)
    # 25 geometric + 25 photometric + 150 generative. All classes get 50;
    # indivisible method×class quotas use deterministic largest remainders.
    quotas = {'geometric': [7, 6, 6, 6], 'photometric': [6, 7, 6, 6], 'generative': [37, 37, 38, 38]}
    require(size == 200, 'V2 volume control is fixed at 200')
    selected = []
    for method, counts in quotas.items():
        for label, count in zip(CLASSES, counts):
            cell = [r for r in rows if r['method'] == method and r['label'] == label]
            require(len(cell) >= count, 'Insufficient eligible CV control cell: ' + method + '/' + label)
            selected.extend(sorted(cell, key=lambda r: digest([seed, r['source_id']]))[:count])
    return sorted(selected, key=lambda r: r['source_id'])


def audit_scope(catalog, scope):
    """V2 membership audit; near-image checks are additionally required by check()."""
    by = {r['source_id']: r for r in catalog}
    require(len(by) == len(catalog), 'Duplicate source IDs')
    ids = scope['variants']
    require(set(ids) == set('ABCDE'), 'Expected A–E')
    require(all(len(v) == len(set(v)) for v in ids.values()), 'Repeated training record')
    blocked_ids = scope['evaluation'] + scope.get('excluded_holdout', [])
    blocked = [by[s] for s in blocked_ids]
    require(all(r['source'] == 'original' for r in blocked), 'Non-original evaluation')
    tokens = {t for r in blocked for t in ex.related_tokens(r, 'hagrid')}
    groups = {r['cv_group_id'] for r in blocked}
    a = set(ids['A'])
    require(all(by[s]['source'] == 'original' and by[s]['split'] == 'train' for s in a), 'Invalid original Train')
    manual = {r['source_id'] for r in catalog if r['source'] == 'manual' and r['cv_group_id'] not in groups}
    synthetic = {r['source_id'] for r in catalog if r['source'] == 'synthetic'
                 and r['parent_source_id'] in a and r['cv_group_id'] not in groups}
    require(set(ids['B']) == a | manual and set(ids['C']) == a | synthetic
            and set(ids['D']) == a | manual | synthetic, 'Incomplete V2 compositions')
    expected = control_rows([by[s] for s in sorted(synthetic)], len(manual), scope['seed'], scope['generative_ready'])
    require(ids['E'] == [s for s in ids['A']] + [r['source_id'] for r in expected], 'V2 control does not reproduce')
    for name, members in ids.items():
        for sid in members:
            row = by[sid]
            require(row['split'] == 'train' and row['cv_group_id'] not in groups
                    and not ex.related_tokens(row, 'hagrid') & tokens, 'Leakage: ' + name + '/' + sid)
            if row['source'] == 'synthetic':
                p = by[row['parent_source_id']]
                require(p['source'] == 'original' and p['source_id'] in a, 'Held-out parent')
                require(all(row.get(k) == p.get(k) for k in ('group_id', 'cv_group_id', 'user_id', 'label')), 'Stale inherited identity')
    return {'passed': True, 'checked_variants': 5, 'evaluation_size': len(scope['evaluation']),
            'H': len(manual), 'S': len(synthetic), 'S_control': len(expected), 'near_audit_required': True}


def scopes_for(catalog, seed, ready):
    from sklearn.model_selection import StratifiedGroupKFold
    original = [r for r in catalog if r['source'] == 'original']
    train, val, test = [[r for r in original if r['split'] == s] for s in ('train', 'validation', 'test')]
    require(tuple(map(len, (train, val, test))) == (2775, 610, 615), 'Main splits changed')
    def scope(real, evaluation, excluded, scope_seed):
        parent_ids = {r['source_id'] for r in real}
        blocked = {r['cv_group_id'] for r in evaluation + excluded}
        manual = [r for r in catalog if r['source'] == 'manual' and r['cv_group_id'] not in blocked]
        syn = [r for r in catalog if r['source'] == 'synthetic' and r['parent_source_id'] in parent_ids and r['cv_group_id'] not in blocked]
        control = control_rows(syn, len(manual), scope_seed, ready)
        parts = ex.variants(real, manual, syn, control)
        value = {'protocol_version': VERSION, 'generative_ready': ready, 'seed': scope_seed,
                 'evaluation': [r['source_id'] for r in evaluation], 'excluded_holdout': [r['source_id'] for r in excluded],
                 'variants': {k: [r['source_id'] for r in v] for k, v in parts.items()},
                 'statistics': {k: ex.statistics(v) for k, v in parts.items()}, 'evaluation_statistics': ex.statistics(evaluation)}
        value['audit'] = audit_scope(catalog, value)
        return value
    final = scope(train, test, val, seed)
    final['validation'] = [r['source_id'] for r in val]
    folds = []
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for number, (tr, ev) in enumerate(splitter.split(np.zeros(len(train)), [r['label'] for r in train], [r['cv_group_id'] for r in train]), 1):
        value = scope([train[i] for i in tr], [train[i] for i in ev], val + test, seed + number)
        value['fold'] = number
        folds.append(value)
    require(Counter(s for f in folds for s in f['evaluation']) == Counter(r['source_id'] for r in train), 'CV is not a partition')
    return final, folds


def registry_digest(catalog, folds):
    fold = {sid: s['fold'] for s in folds for sid in s['evaluation']}
    return digest([[r['source_id'], r['sha256'], r['group_id'], r['cv_group_id'], r.get('user_id'), r['split'], fold[r['source_id']]]
                  for r in sorted(catalog, key=lambda x: x['source_id']) if r['source'] == 'original' and r['split'] == 'train'])


def near_audit(rows, thumbs, config):
    """Strict all-image scan + wider ORIGINAL-only review screen, not auto-linking."""
    all_pairs, review_pairs = [], []
    for values, distance, mae, destination in [
        (rows, config['near_duplicate_hamming'], config['near_duplicate_rgb_mae'], all_pairs),
        ([r for r in rows if r['source'] == 'original'], config['review_hamming'], config['review_rgb_mae'], review_pairs)]:
        buckets = defaultdict(list)
        for i, row in enumerate(values):
            h = int(row['dhash_64'], 16)
            for j in sorted(near_candidates(h, buckets, distance)):
                other = values[j]
                if destination is review_pairs and row['cv_group_id'] == other['cv_group_id']:
                    continue
                if close_image(h, thumbs[row['source_id']], int(other['dhash_64'], 16), thumbs[other['source_id']],
                               {'near_duplicate_hamming': distance, 'near_duplicate_rgb_mae': mae}):
                    destination.append({'members': [other['source_id'], row['source_id']],
                                        'hamming': (h ^ int(other['dhash_64'], 16)).bit_count(),
                                        'rgb_mae': float(np.abs(thumbs[row['source_id']].astype(float) - thumbs[other['source_id']].astype(float)).mean()/255)})
            add_hash(i, h, buckets, distance)
    rejected = {frozenset(sid for sid, _ in d['members']) for d in config['reviewed_pairs'] if d['decision'] == 'unrelated'}
    for pair in all_pairs + review_pairs:
        if frozenset(pair['members']) in rejected:
            pair['review_decision'] = 'unrelated'
    by = {r['source_id']: r for r in rows}
    unresolved = [p for p in all_pairs + review_pairs if len({by[s]['cv_group_id'] for s in p['members']}) > 1
                  and frozenset(p['members']) not in rejected]
    return {'strict_pairs': all_pairs, 'wider_cross_group_candidates': review_pairs,
            'unresolved_pairs': unresolved, 'review_decisions': config['reviewed_pairs']}


def audit_near_scopes(catalog, plan, pairs):
    by = {r['source_id']: r for r in catalog}
    results = []
    for scope in [plan['final'], *plan['cv']]:
        blocked = set(scope['evaluation']) | set(scope['excluded_holdout'])
        for variant, members in scope['variants'].items():
            train = set(members)
            crossings = [p for p in pairs if p.get('review_decision') != 'unrelated' and
                         ((p['members'][0] in train and p['members'][1] in blocked)
                          or (p['members'][1] in train and p['members'][0] in blocked))]
            require(not crossings, f'Near leakage in {variant}/{scope.get("fold", "final")}: {crossings[:1]}')
            results.append({'fold': scope.get('fold'), 'variant': variant, 'train': len(train), 'near_crossings': 0})
        require(not {by[s]['cv_group_id'] for s in scope['variants']['A']} & {by[s]['cv_group_id'] for s in blocked}, 'CV group overlap')
    return results


def validate_source_plan(source_plan, catalog, registry, folds):
    """Must run before model loading in a future Colab consumer. Legacy bundles fail."""
    require(source_plan.get('data_version') == VERSION and source_plan.get('group_registry_sha256') == registry,
            'Obsolete SDXL plan: use the versioned/rebased bundle, not v1 groups')
    require(source_plan.get('models', {}).get('base', {}).get('id') == configuration()['generative_model']
            and source_plan.get('config', {}).get('strength') == .65
            and source_plan['config'].get('hand_protection', {}).get('enabled') is True, 'Wrong SDXL inpainting/protection protocol')
    by = {r['source_id']: r for r in catalog}
    fold = {sid: s['fold'] for s in folds for sid in s['evaluation']}
    jobs = source_plan['jobs']
    for key in ('source_id', 'parent_source_id', 'source_image', 'source_sha256'):
        require(len({j[key] for j in jobs}) == len(jobs), 'Duplicate SDXL source identity')
    for job in jobs:
        relative = Path(job['source_image'])
        require(len(relative.parts) >= 2 and not relative.is_absolute() and '..' not in relative.parts and relative.parts[0] == 'sources'
                and '\\' not in job['source_image'] and ':' not in job['source_image'], 'Unsafe SDXL source path')
        p = by[job['parent_source_id']]
        require(p['source'] == 'original' and p['split'] == job['split'] == job['parent_split'] == 'train', 'Invalid SDXL parent')
        require(job['source_sha256'] == p['sha256'] and job['source_size'] == [p['width'], p['height']], 'SDXL source changed')
        require(job['source_bbox_xywh'] == p['bboxes'][0] and job['requested_label'] == p['label'], 'SDXL annotation changed')
        require(job['parent_cv_validation_fold'] == fold[p['source_id']], 'Stale SDXL fold')
        for field in ('group_id', 'cv_group_id', 'user_id'):
            require(job[field] == p.get(field), 'Stale SDXL ' + field)
            if 'source_catalog_metadata' in job:
                require(job['source_catalog_metadata'][field] == p.get(field), 'Stale nested SDXL ' + field)
    if 'actual_per_class' in source_plan:
        require(Counter(j['requested_label'] for j in jobs) == source_plan['actual_per_class'], 'SDXL class counts changed')
    return True


def load_generative(path, parents, registry, folds, config):
    """Import only reviewed OUTPUT annotations; source BBoxes are never output GT by default."""
    rows = read_jsonl(path) if path else []
    checked_plans = {}
    for row in rows:
        require(row['source_id'].startswith('synthetic:hagrid:sdxl:'), 'Use a distinct generative ID namespace')
        p = parents[row['parent_source_id']]
        require(p['source'] == 'original' and p['split'] == row['split'] == 'train', 'Held-out generated parent')
        require(row['source_sha256'] == p['sha256'], 'Generated parent image changed')
        require(row['label'] == p['label'] and row['labels'] == [p['label']], 'Generated gesture mismatch')
        for box in row['bboxes']:
            ex.xywh_to_yolo(box)
        require(len(row['bboxes']) == len(row['labels']), 'Missing output BBoxes')
        require(all(row.get(k) == p.get(k) for k in ('group_id', 'cv_group_id', 'user_id')), 'Stale generated group/user')
        require(row['annotation_status'] == 'accepted', 'Unreviewed generative image')
        review = row['review']
        require(bool(review['reviewer']) and bool(review['reviewed_at']), 'Missing review provenance')
        datetime.fromisoformat(review['reviewed_at'].replace('Z', '+00:00'))
        require(all(review.get(k) is True for k in ('gesture_valid', 'anatomy_valid', 'all_hands_reviewed', 'bbox_reviewed')), 'Incomplete review')
        generation = row['generation']
        require(generation['model'] == config['generative_model'] and generation['strength'] == config['strength'], 'Wrong generation protocol')
        revision = generation['model_revision']
        require(isinstance(revision, str) and len(revision) == 40 and all(c in '0123456789abcdef' for c in revision), 'Pin model revision')
        require(isinstance(generation['seed'], int) and isinstance(generation['parameters'], dict) and bool(generation['prompt']), 'Missing generation provenance')
        plan_path = Path(generation['source_plan'])
        require(not plan_path.is_absolute() and '..' not in plan_path.parts, 'Nonportable source plan')
        if str(plan_path) not in checked_plans:
            source_plan = read(ROOT / plan_path)
            validate_source_plan(source_plan, list(parents.values()), registry, folds)
            checked_plans[str(plan_path)] = (sha256(ROOT / plan_path), {j['source_id']: j for j in source_plan['jobs']})
        plan_hash, jobs = checked_plans[str(plan_path)]
        require(generation['source_plan_sha256'] == plan_hash, 'Source plan changed')
        require(jobs[row['parent_plan_source_id']]['parent_source_id'] == p['source_id'], 'Wrong plan job parent')
        relative = Path(row['path'])
        require(not relative.is_absolute() and '..' not in relative.parts and (ROOT/relative).resolve().is_relative_to((ROOT/'.local/repeats').resolve()), 'Keep generated files in a new local directory')
        row.update(source='synthetic', method='generative', augmentation_method='generative', is_synthetic=True,
                   annotation_coordinate_space='exif_transposed_image', group_registry_sha256=registry)
        row['yolo_boxes'] = [[CLASSES.index(c), *ex.xywh_to_yolo(b)] for c, b in zip(row['labels'], row['bboxes'])]
    counts = Counter(r['label'] for r in rows)
    require(all(counts[c] <= config['generative_per_class'] for c in CLASSES), 'Too many accepted images')
    return rows


def rebase_source_plan(old, catalog, plan, catalog_hash):
    result = deepcopy(old)
    by = {r['source_id']: r for r in catalog}
    folds = {sid: s['fold'] for s in plan['cv'] for sid in s['evaluation']}
    result.update(data_version=VERSION, group_registry_sha256=plan['group_registry_sha256'],
                  source_catalog_sha256=catalog_hash, superseded_plan_fingerprint=digest(old),
                  code_sha256={p: input_digest(ROOT/p) for p in ['scripts/hagrid/protocol.py', 'configs/hagrid_v2.json']})
    for job in result['jobs']:
        parent = by[job['parent_source_id']]
        job.update({k: parent.get(k) for k in ('group_id', 'cv_group_id', 'user_id')})
        job['parent_cv_validation_fold'] = folds[parent['source_id']]
        job['source_catalog_metadata'] = deepcopy(parent)
    selection = result['selection']
    for key, field in [('unique_group_ids', 'group_id'), ('unique_cv_group_ids', 'cv_group_id'), ('unique_users', 'user_id')]:
        selection[key] = len({j[field] for j in result['jobs']})
    validate_source_plan(result, catalog, plan['group_registry_sha256'], plan['cv'])
    return result


def check_bundle(path, source_plan, catalog, plan):
    validate_source_plan(source_plan, catalog, plan['group_registry_sha256'], plan['cv'])
    expected = {j['source_image']: j for j in source_plan['jobs']}
    names = set()
    with gzip.open(path, 'rb') as stream:
        while stream.read(8*1024*1024):
            pass
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            require(member.name not in names, 'Duplicate tar entry')
            names.add(member.name)
            if member.name == 'plan.json':
                require(member.isfile() and json.load(archive.extractfile(member)) == source_plan, 'Archived plan mismatch')
            elif member.name == 'sources':
                require(member.isdir(), 'Invalid sources directory')
            else:
                require(member.isfile() and member.name in expected, 'Unexpected archive entry')
                payload = archive.extractfile(member).read()
                require(hashlib.sha256(payload).hexdigest() == expected[member.name]['source_sha256'], 'Changed source bytes')
    require(names == set(expected) | {'plan.json', 'sources'}, 'Incomplete bundle')
    return {'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': sha256(path), 'sources': len(expected), 'passed': True}


def rebase_bundles(output, catalog, plan, config, refresh=False):
    destination = output/'sdxl'
    destination.mkdir(exist_ok=refresh)
    results, class_ids = [], []
    for relative in config['sdxl_inputs']:
        source = ROOT/relative
        with tarfile.open(source, 'r:gz') as archive:
            old_payload = archive.extractfile('plan.json').read()
            old = json.loads(old_payload)
        updated = rebase_source_plan(old, catalog, plan, sha256(output/'catalog.jsonl'))
        updated['superseded_plan_sha256'] = hashlib.sha256(old_payload).hexdigest()
        label = 'bulk' if len(updated['actual_per_class']) > 1 else next(iter(updated['actual_per_class']))
        write_json(destination/f'plan_{label}.json', updated)
        name = 'hagrid_sdxl_bulk_sources_v2.tar.gz' if label == 'bulk' else f'hagrid_sdxl_{label}_v2.tar.gz'
        target = destination/name
        temporary = target.with_name(target.name + '.tmp')
        with tarfile.open(source, 'r|gz') as archive, tarfile.open(temporary, 'w:gz', compresslevel=6) as out:
            for member in archive:
                if member.name == 'plan.json':
                    payload = (destination/f'plan_{label}.json').read_bytes()
                    item = deepcopy(member); item.size = len(payload)
                    out.addfile(item, BytesIO(payload))
                elif member.name == 'sources':
                    out.addfile(deepcopy(member))
                else:
                    require(member.isfile() and member.name in {j['source_image'] for j in updated['jobs']}, 'Unexpected old bundle member')
                    out.addfile(deepcopy(member), archive.extractfile(member))
        result = check_bundle(temporary, updated, catalog, plan)
        temporary.replace(target)
        result['path'] = str(target.relative_to(ROOT))
        result.update(supersedes=relative, superseded_archive_sha256=sha256(source), superseded_archive_obsolete_for_v2=True,
                      plan_path=str((destination/f'plan_{label}.json').relative_to(ROOT)), plan_sha256=sha256(destination/f'plan_{label}.json'))
        if label != 'bulk':
            class_ids.extend(j['parent_source_id'] for j in updated['jobs'])
        results.append(result)
        print('Rebased and verified SDXL bundle:', label, result['sources'], flush=True)
    require(len(class_ids) == len(set(class_ids)) == 2775, 'Class bundles overlap or miss parents')
    return results


def refresh_source_bundles(output=DEFAULT):
    """Refresh source tooling provenance only while a version is still a preview."""
    output = new_run_directory(output)
    check(output, verify_images=False)
    catalog, plan = read_jsonl(output/'catalog.jsonl'), read(output/'plan.json')
    require(not plan['training_ready'], 'Do not mutate a ready/used data release; prepare a new version')
    audit = read(output/'audit.json')
    previous = audit.get('sdxl_bundles', [])
    audit['sdxl_bundles'] = rebase_bundles(output, catalog, plan, configuration(), refresh=True)
    # Earlier work-in-progress copies used v1 filenames inside this NEW preview
    # directory. Historical input directories are never modified or removed.
    keep = {str((ROOT/b['path']).resolve()) for b in audit['sdxl_bundles']}
    for item in previous:
        old = (ROOT/item['path']).resolve()
        require(old.parent == (output/'sdxl').resolve(), 'Refusing to remove a file outside the new preview')
        if str(old) not in keep:
            old.unlink()
    write_json(output/'audit.json', audit)
    return {'passed': True, 'bundles': audit['sdxl_bundles']}


def check(output=DEFAULT, verify_images=True):
    output = Path(output)
    catalog, plan = read_jsonl(output/'catalog.jsonl'), read(output/'plan.json')
    require(plan['data_version'] == VERSION, 'Not V2')
    require(registry_digest(catalog, plan['cv']) == plan['group_registry_sha256'], 'Stale registry')
    by = {r['source_id']: r for r in catalog}
    split_ids = {s: {r['source_id'] for r in catalog if r['source'] == 'original' and r['split'] == s}
                 for s in ('train', 'validation', 'test')}
    require(set(plan['final']['variants']['A']) == split_ids['train'] and
            set(plan['final']['evaluation']) == split_ids['test'] and
            set(plan['final']['validation']) == set(plan['final']['excluded_holdout']) == split_ids['validation'], 'Main split membership changed')
    for scope in plan['cv']:
        require(set(scope['evaluation']) <= split_ids['train'] and
                set(scope['variants']['A']) == split_ids['train'] - set(scope['evaluation']) and
                set(scope['excluded_holdout']) == split_ids['validation'] | split_ids['test'], 'Invalid CV membership')
    selected = [r for r in catalog if r['source'] == 'synthetic' and r['method'] in METHODS[:2]]
    require(Counter((r['label'], r['method']) for r in selected) == {(c, m):125 for c in CLASSES for m in METHODS[:2]}, 'Conventional quotas changed')
    require({r['source_id'] for r in selected} == {r['source_id'] for r in select_conventional(read_jsonl(ROOT/configuration()['catalog']), plan['seed'])}, 'Selection not reproducible')
    generated = [r for r in catalog if r['source'] == 'synthetic' and r['method'] == 'generative']
    require(plan['training_ready'] == (Counter(r['label'] for r in generated) == {c:750 for c in CLASSES}), 'Invalid readiness flag')
    for row in catalog:
        require(row['labels'] and len(row['labels']) == len(row['bboxes']), 'Invalid annotations')
        for box in row['bboxes']:
            ex.xywh_to_yolo(box)
        require(row.get('pixel_hash_space') == 'RGB_after_EXIF_transpose_with_dimensions', 'Mixed pixel convention')
        if verify_images:
            pixels, dhash, _ = inspect_image(row)
            require(pixels == row['pixel_sha256'] and dhash == row['dhash_64'], 'Image fingerprint mismatch')
        if row['source'] == 'synthetic':
            p = by[row['parent_source_id']]
            require(all(row.get(k) == p.get(k) for k in ('group_id', 'cv_group_id', 'user_id', 'label')), 'Stale child group')
    for field in ('source_id', 'sha256', 'pixel_sha256'):
        require(len({r[field] for r in catalog}) == len(catalog), 'Exact duplicates: ' + field)
    for scope in [plan['final'], *plan['cv']]:
        audit_scope(catalog, scope)
        require(scope['statistics'] == {k: ex.statistics([by[s] for s in ids]) for k, ids in scope['variants'].items()}, 'Stale statistics')
    require(Counter(s for f in plan['cv'] for s in f['evaluation']) == Counter(plan['final']['variants']['A']), 'CV partition changed')
    audit = read(output/'audit.json')
    require(audit['catalog_sha256'] == sha256(output/'catalog.jsonl') and audit['plan_sha256'] == sha256(output/'plan.json'), 'Audit identity changed')
    require(not audit['near_images']['unresolved_pairs'], 'Unreviewed image dependency')
    require(digest(audit['near_images']) == plan['near_audit_sha256'], 'Near-image audit changed')
    audit_near_scopes(catalog, plan, audit['near_images']['strict_pairs'])
    require(all(input_digest(ROOT/p) == h for p, h in plan['input_sha256'].items()), 'Version input changed')
    if verify_images:
        for bundle in audit.get('sdxl_bundles', []):
            path = ROOT/bundle['path']
            require(sha256(path) == bundle['sha256'], 'SDXL bundle changed')
            with tarfile.open(path, 'r:gz') as archive:
                source_plan = json.load(archive.extractfile('plan.json'))
            require(read(ROOT/bundle['plan_path']) == source_plan and sha256(ROOT/bundle['plan_path']) == bundle['plan_sha256'], 'Standalone SDXL plan changed')
            require(all(input_digest(ROOT/p) == h for p, h in source_plan['code_sha256'].items()), 'Source preparation code changed; refresh preview bundles or create a new release')
            check_bundle(path, source_plan, catalog, plan)
    return {'passed': True, 'records': len(catalog), 'main_splits': plan['main_splits'],
            'cv_evaluation_sizes': [len(s['evaluation']) for s in plan['cv']], 'training_ready': plan['training_ready']}


def require_ready(data):
    """No accidental training on 1000-only preview or on stale group manifests."""
    data = Path(data)
    plan = read(data/'plan.json')
    require(plan.get('data_version') == VERSION, 'Historical HaGRID inputs are frozen; use hagrid_v2')
    check(data, verify_images=False)
    require(plan['training_ready'], 'V2 is a preview: 3000 reviewed generative images are still required')
    return plan


def prepare(output=DEFAULT, generative=None):
    config = configuration()
    output = new_run_directory(output)
    require(output != ROOT/'.local/repeats' and output.is_relative_to((ROOT/'.local/repeats').resolve()), 'Use a new Git-ignored directory under .local/repeats')
    require(not output.exists(), 'Choose a new version directory; existing versions are immutable')
    base = read_jsonl(ROOT/config['catalog'])
    old_plan = read(ROOT/config['plan'])
    original_splits = {r['source_id']: r['split'] for r in base if r['source'] == 'original'}
    manual = [r for r in base if r['source'] == 'manual']
    rebuilt = {r['source_id']: r for r in build_manual_annotations(template_rows=manual)}
    require(all(rebuilt[r['source_id']]['bboxes'] == r['bboxes'] and rebuilt[r['source_id']]['annotation_provenance'] == r['annotation_provenance'] for r in manual), 'Manual means/additions changed')
    rows = reviewed_groups(base, config['reviewed_pairs'])
    print('Checking source image hashes and EXIF fingerprints...', flush=True)
    thumbs, normalized = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (row, (pixels, dhash, thumb)) in enumerate(zip(rows, pool.map(inspect_image, rows)), 1):
            if pixels != row['pixel_sha256']:
                require(row['source'] == 'manual', 'Unexpected pixel hash difference')
                row['legacy_pixel_sha256'] = row['pixel_sha256']
                normalized.append(row['source_id'])
            row.update(pixel_sha256=pixels, dhash_64=dhash, pixel_hash_space=config['pixel_hash_space'])
            thumbs[row['source_id']] = thumb
            if i % 1000 == 0:
                print('Source images checked:', i, flush=True)
    by = {r['source_id']: r for r in rows}
    for row in rows:
        if row['source'] == 'synthetic':
            parent = by[row['parent_source_id']]
            require(row['split'] == parent['split'] == 'train' and parent['source'] == 'original', 'Invalid conventional parent')
    selected = select_conventional(rows, config['seed'], config['conventional_per_class_method'])
    catalog = sorted([r for r in rows if r['source'] != 'synthetic'] + selected, key=lambda r: r['source_id'])
    final, folds = scopes_for(catalog, config['seed'], False)
    registry = registry_digest(catalog, folds)
    generated = load_generative(generative, by, registry, folds, config)
    for row in generated:
        pixels, dhash, thumb = inspect_image(row)
        require(row.get('pixel_sha256', pixels) == pixels, 'Generated pixel hash mismatch')
        row.update(pixel_sha256=pixels, dhash_64=dhash, pixel_hash_space=config['pixel_hash_space'])
        thumbs[row['source_id']] = thumb
    for field in ('source_id', 'sha256', 'pixel_sha256'):
        require(len({r[field] for r in rows + generated}) == len(rows) + len(generated),
                'Generated image duplicates an existing source/pool image: ' + field)
    catalog = sorted(catalog + generated, key=lambda r: r['source_id'])
    ready = Counter(r['label'] for r in generated) == {c: config['generative_per_class'] for c in CLASSES}
    final, folds = scopes_for(catalog, config['seed'], ready)
    require(registry_digest(catalog, folds) == registry, 'Generated images changed parent CV registry')
    require(original_splits == {r['source_id']: r['split'] for r in catalog if r['source'] == 'original'}, 'Main splits changed')
    print('Auditing perceptual neighbours across full source pool and all CV scopes...', flush=True)
    near = near_audit(rows + generated, thumbs, config)
    require(not near['unresolved_pairs'], 'Review new near-image links before publishing: ' + str(near['unresolved_pairs'][:3]))
    inputs = {str(CONFIG.relative_to(ROOT)): input_digest(CONFIG), config['catalog']: sha256(ROOT/config['catalog']),
              config['plan']: sha256(ROOT/config['plan'])}
    for relative in ['data/annotations/hagrid/hagrid_training_final.jsonl', 'data/annotations/hagrid/hagrid_labeled_participant_1.json',
                     'data/annotations/hagrid/hagrid_labeled_participant_2.json']:
        inputs[relative] = sha256(ROOT/relative)
    if generative:
        inputs[str(Path(generative).resolve().relative_to(ROOT))] = sha256(generative)
    plan = {'schema_version': 2, 'dataset': 'hagrid', 'data_version': VERSION, 'seed': config['seed'],
            'variants': ex.VARIANTS, 'classes': list(CLASSES), 'methods': list(METHODS),
            'main_splits': dict(Counter(original_splits.values())), 'group_registry_sha256': registry,
            'training_ready': ready, 'status': 'ready' if ready else 'awaiting_reviewed_generative_images',
            'target_synthetic': {'geometric': 500, 'photometric': 500, 'generative': 3000},
            'actual_synthetic': dict(Counter(r['method'] for r in catalog if r['source'] == 'synthetic')),
            'missing_generative_per_class': {c: 750 - sum(r['label'] == c for r in generated) for c in CLASSES},
            'input_sha256': inputs, 'final': final, 'cv': folds, 'comparison': config['comparison'],
            'near_audit_sha256': digest(near),
            'info': {'manual_rule': 'mean_of_two_participants_with_separate_technical_additions',
                     'pixel_hash_space': config['pixel_hash_space'], 'preview_not_a_completed_C_D_E_experiment': not ready},
            'cv_runs': 25, 'final_runs': 5, 'model_metrics_computed': False}
    scopes = audit_near_scopes(catalog, plan, near['strict_pairs'])
    moved = sum({sid: f['fold'] for f in old_plan['cv'] for sid in f['evaluation']}[sid] != f['fold'] for f in folds for sid in f['evaluation'])
    old_by = {r['source_id']: r for r in base}
    changed = [r['source_id'] for r in rows if r['cv_group_id'] != old_by[r['source_id']]['cv_group_id']]
    output.mkdir(parents=True)
    write_jsonl(output/'catalog.jsonl', catalog)
    write_json(output/'plan.json', plan)
    audit = {'passed': True, 'catalog_sha256': sha256(output/'catalog.jsonl'), 'plan_sha256': sha256(output/'plan.json'),
             'manual_pixel_hashes_normalized': normalized, 'manual_objects': sum(len(r['bboxes']) for r in manual),
             'changed_cv_group_sources_in_full_pool': changed, 'originals_changed_cv_fold': moved,
             'main_splits_unchanged': True, 'conventional_selection': [r['source_id'] for r in selected],
             'near_images': near, 'scope_checks': scopes, 'generative_reviewed': len(generated)}
    write_json(output/'audit.json', audit)
    bundles = rebase_bundles(output, catalog, plan, config)
    audit['sdxl_bundles'] = bundles
    write_json(output/'audit.json', audit)
    return check(output, verify_images=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check', 'check-source-plan', 'refresh-source-bundles'])
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--generative', type=Path)
    parser.add_argument('--source-plan', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        result = prepare(args.output, args.generative)
    elif args.action == 'check':
        result = check(args.output)
    elif args.action == 'refresh-source-bundles':
        result = refresh_source_bundles(args.output)
    else:
        require(args.source_plan is not None, '--source-plan is required')
        check(args.output, verify_images=False)
        catalog, plan = read_jsonl(args.output/'catalog.jsonl'), read(args.output/'plan.json')
        result = {'passed': validate_source_plan(read(args.source_plan), catalog, plan['group_registry_sha256'], plan['cv'])}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
