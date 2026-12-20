"""Чтение реальных изображений и bbox; EXIF-ориентация учитывается."""
from __future__ import annotations

from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import json
import pandas as pd
from PIL import Image, ImageOps
from scripts.common import ROOT, CLASSES, read, read_jsonl, require, load_catalog, sha256
sha256_file=sha256
MANUAL_RULE = 'mean_of_two_participants_with_separate_technical_additions'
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

def original():
    frame=pd.read_csv(ROOT/'results/hagrid/metadata/image_metadata.csv')
    return frame[frame.source.eq('original')].copy()

def annotation_boxes(path, include_metadata=False):
    from scripts.experiments import xywh_to_yolo
    rows=[]
    seen=set()
    for task in read(path):
        sid=task['data']['source_id']
        require(sid not in seen, 'Duplicate annotation source_id: '+sid)
        seen.add(sid)
        active=[a for a in task['annotations'] if not a.get('was_cancelled')]
        require(bool(active), 'No active annotation: '+sid)
        annotation=max(active,key=lambda a:(a.get('updated_at') or '',a.get('created_at') or '',a.get('id',0)))
        for result in annotation['result']:
            v=result['value']
            if 'rectanglelabels' in v:
                require(len(v['rectanglelabels'])==1 and v['rectanglelabels'][0] in CLASSES, 'Invalid gesture: '+sid)
                require(v.get('rotation',0)==result.get('image_rotation',0)==0, 'Rotated annotation: '+sid)
                row={'source_id':sid,'label':v['rectanglelabels'][0],
                     'bbox':[v[k]/100 for k in ['x','y','width','height']]}
                xywh_to_yolo(row['bbox'])
                if include_metadata:
                    row.update(width=result['original_width'],height=result['original_height'],image_url=task['data']['image'])
                rows.append(row)
    return rows


def match_annotation_boxes(left, right, min_iou=.5):
    """One-to-one maximum total IoU, separately for each photograph and class.

    Canonical ordering makes the result independent of export/result order.
    Missing objects, class conflicts and implausible pairs require explicit review.
    """
    from scripts.metrics import bbox_iou_xywh
    def grouped(rows):
        groups=defaultdict(list)
        for row in rows:
            groups[(row['source_id'],row['label'])].append(row)
        return {key:sorted(values,key=lambda r:tuple(r['bbox'])) for key,values in groups.items()}
    a,b=grouped(left),grouped(right)
    require(a.keys()==b.keys(), 'Unmatched photographs/classes in participant exports')
    matched=[]
    for key in sorted(a):
        first,second=a[key],b[key]
        require(len(first)==len(second), 'Unmatched objects: '+str(key))
        @lru_cache(maxsize=None)
        def solve(index, used):
            if index==len(first): return 0.,()
            candidates=[]
            for j in range(len(second)):
                if not used & (1<<j):
                    score,pairs=solve(index+1,used | (1<<j))
                    candidates.append((score+bbox_iou_xywh(first[index]['bbox'],second[j]['bbox']),(j,)+pairs))
            return min(candidates,key=lambda item:(-item[0],item[1]))
        _,indices=solve(0,0)
        for i,j in enumerate(indices):
            overlap=bbox_iou_xywh(first[i]['bbox'],second[j]['bbox'])
            require(overlap>=min_iou, 'Low IoU; review required: '+str(key))
            matched.append((first[i],second[j],overlap))
    return matched


def build_manual_annotations(root=ROOT, template_rows=None):
    """Rebuild from immutable exports and reviewed additions, never from final boxes."""
    from scripts.experiments import xywh_to_yolo
    root=Path(root)
    config=read(root/'configs/hagrid_manual_enrichment.json')
    reference=config['training_reference']
    paths=config['label_studio']['participant_files']
    require(len(paths)==2, 'Exactly two participant exports required')
    exports={p:sha256(root/p) for p in paths}
    frozen=read(root/'data/annotations/hagrid/hagrid_training_final_metadata.json')['exports']
    require(exports==frozen, 'Original participant export changed')
    first,second=[annotation_boxes(root/p,include_metadata=True) for p in paths]
    pairs=match_annotation_boxes(first,second)
    require(len(pairs)==200, 'Expected 200 independently paired objects')
    templates=template_rows if template_rows is not None else read_jsonl(root/reference['final_training_file'])
    by_id={r['source_id']:deepcopy(r) for r in templates}
    require(len(by_id)==len(templates)==200, 'Expected 200 unique manual photographs')
    require(set(by_id)=={a['source_id'] for a,_,_ in pairs}, 'Manual inventory differs from exports')
    additions=reference['visual_review']['issues']
    require(len(additions)==3 and {r['source_id'] for r in additions}==
            {'hagrid_manual:022','hagrid_manual:068','hagrid_manual:110'}, 'Unexpected technical additions')
    for row in by_id.values():
        require(sha256(root/row['path'])==row['sha256'], 'Manual photograph changed: '+row['source_id'])
        with Image.open(root/row['path']) as image:
            orientation=int(image.getexif().get(274,1))
            size=image.size[::-1] if orientation in (5,6,7,8) else image.size
        require(size==(row['width'],row['height']), 'EXIF dimensions differ: '+row['source_id'])
        row.update(labels=[],bboxes=[],annotation_provenance=[],annotation_rule=MANUAL_RULE,
                   annotation_reference=reference['final_training_file'])
    for a,b,overlap in pairs:
        row=by_id[a['source_id']]
        require((a['width'],a['height'])==(b['width'],b['height'])==(row['width'],row['height'])
                and a['image_url']==b['image_url'], 'Participant image coordinate spaces differ')
        box=[(x+y)/2 for x,y in zip(a['bbox'],b['bbox'])]
        xywh_to_yolo(box)
        row['labels'].append(a['label']);row['bboxes'].append(box)
        row['annotation_provenance'].append({'origin':'arithmetic_mean_of_two_participants',
            'coordinate_space':'exif_transposed_image','exports':exports,
            'participant_bboxes_xywh':[a['bbox'],b['bbox']],'matching_iou':overlap})
    for addition in additions:
        row=by_id[addition['source_id']]
        require(addition['image_sha256']==row['sha256'] and
                (addition['width'],addition['height'])==(row['width'],row['height']), 'Technical addition image changed')
        require(addition['origin']=='assistant_targeted_technical_review' and
                addition['independent_human_annotation'] is False, 'Technical provenance must remain explicit')
        box=addition['added_bbox_xywh'];xywh_to_yolo(box)
        row['labels'].append(addition['label']);row['bboxes'].append(deepcopy(box))
        row['annotation_provenance'].append({k:deepcopy(addition[k]) for k in
            ['origin','independent_human_annotation','date','coordinate_space','label','xyxy_pixels','finding']})
    for row in by_id.values():
        row['yolo_boxes']=[[CLASSES.index(c),*xywh_to_yolo(b)] for c,b in zip(row['labels'],row['bboxes'])]
    rows=[by_id[sid] for sid in sorted(by_id)]
    require(sum(len(r['bboxes']) for r in rows)==203, 'Expected 203 final objects')
    return rows

def working_rows():
    return [r for r in load_catalog('hagrid')[0] if r['source']=='original']

def image_examples(kind):
    return [r for r in read(ROOT/'results/hagrid/metadata/image_examples.json') if r['kind']==kind]

def open_image(row):
    return ImageOps.exif_transpose(Image.open(ROOT/row.get('image',row.get('path')))).convert('RGB')
