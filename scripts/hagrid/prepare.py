"""Чтение реальных изображений и bbox; EXIF-ориентация учитывается."""
from __future__ import annotations

from pathlib import Path
from collections import Counter
import json
import pandas as pd
from PIL import Image, ImageOps
from scripts.common import ROOT, CLASSES, read, load_catalog, sha256
sha256_file=sha256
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

def annotation_boxes(path):
    rows=[]
    for task in read(path):
        active=[a for a in task['annotations'] if not a.get('was_cancelled')]
        annotation=max(active,key=lambda a:(a.get('updated_at') or '',a.get('created_at') or '',a.get('id',0)))
        for result in annotation['result']:
            v=result['value']
            if 'rectanglelabels' in v:
                rows.append({'source_id':task['data']['source_id'],'label':v['rectanglelabels'][0],
                    'bbox':[v[k]/100 for k in ['x','y','width','height']]})
    return rows

def working_rows():
    return [r for r in load_catalog('hagrid')[0] if r['source']=='original']

def image_examples(kind):
    return [r for r in read(ROOT/'results/hagrid/metadata/image_examples.json') if r['kind']==kind]

def open_image(row):
    return ImageOps.exif_transpose(Image.open(ROOT/row.get('image',row.get('path')))).convert('RGB')
