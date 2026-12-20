"""Метрики задачи, парный групповой bootstrap и доверительные интервалы."""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any
import numpy as np
from scripts.common import CLASSES, SEED, require

PAIRS = [('B','A'),('C','A'),('D','A'),('E','A'),('B','E'),('D','C'),('D','B')]

def _values(items):
    return list(items.tolist() if hasattr(items, "tolist") else items)


def flatten_text_metrics(metrics):
    values={k:v for k,v in metrics.items() if k not in ['per_class','confusion_matrix']}
    for label,row in metrics['per_class'].items():
        values.update({f'{key}_{label}':value for key,value in row.items()})
    (tn,fp),(fn,tp)=metrics['confusion_matrix']
    return dict(values,tn=tn,fp=fp,fn=fn,tp=tp)


def save_ap_statistics(path, records):
    """Persist validator TP masks before coordinate clipping, including empty frames."""
    def joined(key,shape,dtype):
        return np.concatenate([np.asarray(r[key],dtype=dtype).reshape(shape) for r in records])
    np.savez_compressed(path,source_ids=np.array([r['source_id'] for r in records]),
        groups=np.array([r['cv_group_id'] for r in records]),
        prediction_offsets=np.cumsum([0]+[len(r['conf']) for r in records]),
        target_offsets=np.cumsum([0]+[len(r['target_cls']) for r in records]),
        tp=joined('tp',(-1,10),bool),conf=joined('conf',(-1,),float),
        pred_cls=joined('pred_cls',(-1,),int),target_cls=joined('target_cls',(-1,),int))


def load_ap_groups(path):
    with np.load(path,allow_pickle=False) as data:
        by_group={}
        for i,group in enumerate(data['groups']):
            a,b=data['prediction_offsets'][i:i+2];c,d=data['target_offsets'][i:i+2]
            entry=(data['tp'][a:b],data['conf'][a:b],data['pred_cls'][a:b],data['target_cls'][c:d])
            by_group.setdefault(str(group),[]).append(entry)
        return {key:tuple(np.concatenate([r[k] for r in rows]) for k in range(4))
                for key,rows in by_group.items()}


def ap_from_statistics(path):
    from ultralytics.utils.metrics import ap_per_class
    with np.load(path,allow_pickle=False) as data:
        result=ap_per_class(data['tp'],data['conf'],data['pred_cls'],data['target_cls'])
    return result[6],result[5]
def text_metrics(labels, probabilities):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix, log_loss
    probabilities = np.asarray(probabilities)
    require(probabilities.shape == (len(labels), 2) and len(labels) > 0, "invalid probability shape")
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all()
            and (probabilities <= 1).all() and np.allclose(probabilities.sum(axis=1), 1), "invalid probabilities")
    prediction = np.argmax(probabilities, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, prediction, average="binary", pos_label=1, zero_division=0)
    pc, rc, fc, support = precision_recall_fscore_support(labels, prediction, labels=[0, 1], zero_division=0)
    return {"accuracy": accuracy_score(labels, prediction), "precision": precision, "recall": recall,
            "f1": f1, "f1_macro": f1_score(labels, prediction, average="macro", labels=[0, 1], zero_division=0),
            "f1_negative": float(fc[0]), "f1_positive": float(fc[1]),
            "per_class": {str(c): {"precision": float(pc[c]), "recall": float(rc[c]),
                                    "f1": float(fc[c]), "support": int(support[c])} for c in (0, 1)},
            "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
            "log_loss": log_loss(labels, probabilities, labels=[0, 1])}
def sample_sd(values):
    require(len(values) >= 2, 'Sample SD requires at least two observations')
    return float(np.std(values, ddof=1))


def degradation(clean, distorted):
    return {'absolute_drop_pp': 100 * (clean - distorted),
            'relative_drop_percent': 100 * (clean - distorted) / clean if clean else None}


def check_prediction_rows(truth, predictions):
    ids = [row['source_id'] for row in truth]
    require(len(set(ids)) == len(ids), 'Duplicate ground-truth IDs')
    by_id = {row['source_id']: row for row in predictions}
    require(len(by_id) == len(predictions) == len(ids) and set(ids) == set(by_id), 'Missing/duplicate predictions')
    for row in truth:
        pred = by_id[row['source_id']]
        require(row['cv_group_id'] == pred['cv_group_id'], 'Prediction group mismatch')
        require(len(pred['confidence']) == len(pred['class_id']) == len(pred['xyxyn']), 'Malformed detections')
        require(len(pred['confidence'])<=300,'max_det exceeded')
        require(len(row['labels']) == len(row['bboxes']), 'Malformed GT')
        boxes=np.asarray(pred['xyxyn'],dtype=float).reshape(-1,4)
        conf=np.asarray(pred['confidence'],dtype=float)
        require(set(pred['class_id']) <= set(range(4)) and np.isfinite(boxes).all() and np.isfinite(conf).all()
                   and ((conf>=.001-1e-9)&(conf<=1)).all(), 'Invalid detection')
    return by_id


def prepare_ap(truth, predictions):
    """Image-local Ultralytics matching, reusable under whole-image/group resampling.

    Each repetition below is a separate virtual image: matching is never performed
    across copies. Repeating its TP arrays AND target objects is exactly equivalent
    to recomputing that image's unchanged one-to-one matching with fresh IDs.
    """
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou
    by_id = check_prediction_rows(truth, predictions)
    validator = object.__new__(BaseValidator)
    validator.iouv = torch.linspace(.5, .95, 10)
    groups = {}
    for row in truth:
        pred = by_id[row['source_id']]
        boxes = np.asarray(row['bboxes'], dtype=np.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        true_cls = np.asarray([CLASSES.index(c) for c in row['labels']], dtype=int)
        pred_cls = np.asarray(pred['class_id'], dtype=int)
        predicted = torch.tensor(pred['xyxyn'], dtype=torch.float32).reshape(-1, 4)
        # Ultralytics IoU has an additive epsilon in pixel units. Normalized
        # coordinates would materially bias IoU for the smallest target boxes.
        scale = torch.tensor([row['width'], row['height'], row['width'], row['height']])
        overlap = box_iou(torch.from_numpy(boxes)*scale, predicted*scale)
        tp = validator.match_predictions(torch.from_numpy(pred_cls), torch.from_numpy(true_cls), overlap).numpy()
        entry = (tp, np.asarray(pred['confidence']), pred_cls, true_cls)
        groups.setdefault(row['cv_group_id'], []).append(entry)
    return {group: tuple(np.concatenate([r[k] for r in rows]) for k in range(4)) for group, rows in groups.items()}


def resampled_ap(groups, selected):
    from ultralytics.utils.metrics import ap_per_class
    # Do not deduplicate selected: every copy contributes detections AND all GT.
    arrays = tuple(np.concatenate([groups[group][k] for group in selected]) for k in range(4))
    result = ap_per_class(*arrays)
    require(result[6].tolist() == [0, 1, 2, 3], 'Bootstrap sample omits a class; protocol needs explicit absent-class policy')
    return result[5]
def detection_counts(row, prediction):
    """Fixed-threshold micro P/R/F1 plus class-agnostic IoU confusion matching."""
    gt = [(CLASSES.index(c), [b[0], b[1], b[0] + b[2], b[1] + b[3]]) for c, b in zip(row["labels"], row["bboxes"])]
    pred = [(int(c), b) for c, b, conf in zip(prediction["class_id"], prediction["xyxyn"], prediction["confidence"]) if conf >= .25]
    def iou(a, b):
        area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return area / max(1e-12, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)
    pairs = sorted([(iou(a[1], b[1]), i, j) for i, a in enumerate(gt) for j, b in enumerate(pred)], reverse=True)
    def match(same_class):
        used_gt, used_pred, matches = set(), set(), []
        for overlap, i, j in pairs:
            if overlap < .5 or i in used_gt or j in used_pred or (same_class and gt[i][0] != pred[j][0]):
                continue
            used_gt.add(i)
            used_pred.add(j)
            matches.append((i, j))
        return used_gt, used_pred, matches
    left, right, matches = match(True)
    counts = [len(matches), len(pred) - len(right), len(gt) - len(left)]
    left, right, matches = match(False)
    matrix = [[0] * 5 for _ in range(5)]
    for i, j in matches:
        matrix[gt[i][0]][pred[j][0]] += 1
    for i, value in enumerate(gt):
        if i not in left:
            matrix[value[0]][4] += 1
    for j, value in enumerate(pred):
        if j not in right:
            matrix[4][value[0]] += 1
    return counts, matrix
def bootstrap_f1(labels, probabilities, groups, repeats=2000, seed=SEED):
    """Use exactly the same group draws for every fixed model, recomputing F1."""
    from sklearn.metrics import f1_score
    labels, groups = np.asarray(labels), np.asarray(groups)
    predictions = [np.asarray(p).argmax(axis=1) for p in probabilities]
    require(len(labels) == len(groups) and len(labels) > 0 and
               all(len(p) == len(labels) for p in predictions), 'unaligned predictions')
    keys = sorted(set(groups))
    indices = [np.flatnonzero(groups == g) for g in keys]
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(indices), size=(repeats, len(indices)))
    scores = np.empty((repeats, len(predictions)))
    for i in range(repeats):
        sample = np.concatenate([indices[k] for k in draws[i]])
        for j, prediction in enumerate(predictions):
            scores[i, j] = f1_score(labels[sample], prediction[sample], labels=[0, 1], average='macro', zero_division=0)
    return keys, draws, scores
def bootstrap_ap(models, repeats=2000, seed=SEED):
    keys = sorted(models['A'])
    require(all(sorted(v) == keys for v in models.values()), 'Unpaired bootstrap groups')
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(repeats, len(keys)))
    maps = np.zeros((repeats, 5))
    for i, draw in enumerate(draws):
        selected = [keys[j] for j in draw]
        for j, variant in enumerate('ABCDE'):
            maps[i, j] = resampled_ap(models[variant], selected).mean()
    return keys, draws, maps
def cohens_kappa(left: Iterable[Any], right: Iterable[Any]) -> float | None:
    """Вычислить каппу Коэна для двух последовательностей категорий."""

    left_values = _values(left)
    right_values = _values(right)
    if not left_values or len(left_values) != len(right_values):
        return None
    labels = set(left_values) | set(right_values)
    observed = sum(a == b for a, b in zip(left_values, right_values)) / len(left_values)
    expected = sum(
        left_values.count(label) / len(left_values)
        * right_values.count(label) / len(right_values)
        for label in labels
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1 - expected)

def interval_effect(low, high):
    require(low <= high, 'Перепутаны границы интервала')
    return 'positive' if low > 0 else 'negative' if high < 0 else 'uncertain'

def paired_intervals(scores, points):
    import pandas as pd
    values=np.asarray(scores)
    # Arrays retain the historical alphabetical column convention; a frame
    # declares its own column order. Dictionary insertion order is irrelevant.
    names = list(scores.columns) if hasattr(scores, 'columns') else sorted(points)
    require(set(names) == set(points) and set(names) in [set('ABCDE'), set('ABCDEF'), {'F'}],
            'Unexpected model columns')
    require(values.ndim==2 and values.shape[1]==len(names), 'Нужны общие повторы моделей')
    pairs = [p for p in PAIRS if set(p) <= set(names)]
    if 'F' in names and 'A' in names:
        pairs += [('F','A'),('F','B'),('F','E'),('D','F'),('C','E')]
    rows=[]
    for a,b in pairs:
        delta=100*(values[:,names.index(a)]-values[:,names.index(b)])
        low,high=np.quantile(delta,[.025,.975],method='linear')
        rows.append(dict(comparison=f'{a}-{b}',delta_pp=100*(points[a]-points[b]),
                         ci95_low_pp=low,ci95_high_pp=high,effect=interval_effect(low,high)))
    return pd.DataFrame(rows, columns=['comparison','delta_pp','ci95_low_pp','ci95_high_pp','effect'])

def bbox_iou_xywh(a,b):
    x=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    y=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    intersection=x*y
    union=a[2]*a[3]+b[2]*b[3]-intersection
    return intersection/union if union>0 else 0.

def fixed_recompute(truth, predictions):
    by_id = check_prediction_rows(truth, predictions)
    totals, confusion = np.zeros(3, dtype=int), np.zeros((5, 5), dtype=int)
    for row in truth:
        counts, matrix = detection_counts(row, by_id[row['source_id']])
        totals += counts
        confusion += matrix
    tp, fp, fn = totals.tolist()
    return {'tp_fp_fn': [tp, fp, fn], 'confusion_matrix': confusion.tolist(),
            'precision': tp/(tp+fp) if tp+fp else 0, 'recall': tp/(tp+fn) if tp+fn else 0,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}
