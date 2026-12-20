"""Оценка новых детекторов; отдельный анализ архивного экспорта после clipping."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from copy import deepcopy
import gzip, hashlib, json, time
import numpy as np
import pandas as pd
from PIL import Image
from scripts.common import (ROOT, SEED, CLASSES, require, read, write_json,
                            write_jsonl, sha256, run_data, save_table, new_run_directory)
from scripts.metrics import (prepare_ap, resampled_ap, bootstrap_ap, paired_intervals, detection_counts,
                            fixed_recompute, degradation, save_ap_statistics, load_ap_groups, ap_from_statistics)
def corrupt(image, source_id, specification):
    """Deterministic paired corruption; never changes the source photograph or GT."""
    from PIL import Image, ImageEnhance
    import numpy as np
    if "gaussian_noise_std_0_1" in specification:
        seed = int(hashlib.sha256((str(SEED) + source_id + json.dumps(specification, sort_keys=True)).encode()).hexdigest()[:16], 16)
        value = np.asarray(image).astype(np.float32) / 255
        value = np.clip(value + np.random.default_rng(seed).normal(0, specification["gaussian_noise_std_0_1"], value.shape), 0, 1)
        return Image.fromarray(np.rint(value * 255).astype(np.uint8))
    if "brightness_factor" in specification:
        return ImageEnhance.Brightness(image).enhance(specification["brightness_factor"])
    return image.copy()

def predictions():
    with gzip.open(ROOT/'results/hagrid/predictions/test_predictions.json.gz','rt',encoding='utf-8') as stream:
        return json.load(stream)

def test_metrics():
    data=predictions();result={}
    for v,rows in data['predictions'].items():
        by_id={r['source_id']:r for r in rows}
        tp,fp,fn=np.sum([detection_counts(r,by_id[r['source_id']])[0] for r in data['truth']],axis=0)
        precision=tp/(tp+fp) if tp+fp else 0;recall=tp/(tp+fn) if tp+fn else 0
        result[v]={'tp':int(tp),'fp':int(fp),'fn':int(fn),'precision':precision,'recall':recall,
                   'f1':2*precision*recall/(precision+recall) if precision+recall else 0}
    return result

def ap_models():
    data=predictions()
    return {v:prepare_ap(data['truth'],rows) for v,rows in data['predictions'].items()}

def bootstrap(repeats=2000):
    models=ap_models()
    points={v:resampled_ap(groups,sorted(groups)).mean() for v,groups in models.items()}
    _,_,scores=bootstrap_ap(models,repeats=repeats)
    return paired_intervals(scores,points)

def distort_image(image,source_id,specification):
    changed=corrupt(image,source_id,specification)
    if 'jpeg_quality' in specification:
        buffer=BytesIO();changed.save(buffer,format='JPEG',quality=specification['jpeg_quality']);buffer.seek(0)
        changed=Image.open(buffer).convert('RGB')
    return changed


def condition_profile(protocol, noise=True):
    return [('clean',{})]+(
        [(f'gaussian_{v}',{'gaussian_noise_std_0_1':v}) for v in protocol['gaussian_noise_std_0_1']]+
        [(f'brightness_{v}',{'brightness_factor':v}) for v in protocol['brightness_factor']]+
        [(f'jpeg_{v}',{'jpeg_quality':v}) for v in protocol['jpeg_quality']] if noise else [])


def evaluation_profile(series, manifest, variants):
    """Read the saved evaluation protocol; variant membership is checked separately."""
    protocol = read(Path(series)/'test/protocol.json')
    require(protocol['configuration_sha256'] == manifest['configuration_sha256'], 'Evaluation configuration mismatch')
    require(protocol['variants'] == variants, 'Evaluation protocol variants differ')
    require(protocol['test_ids'] and len(protocol['test_ids']) == len(set(protocol['test_ids'])),
            'Invalid evaluation Test IDs')
    require(protocol['device'] and protocol['ap_basis'] == 'validator_tp_masks_before_clipping',
            'Unknown evaluation device or AP basis')
    require(protocol['conditions'] and len(protocol['conditions']) == len(set(protocol['conditions'])),
            'Invalid evaluation conditions')
    require(protocol.get('schema_version', 1) == 1, 'Unknown evaluation schema')
    if 'evaluation' in protocol:
        require(protocol['evaluation'] == evaluation_metadata(series, manifest['configuration'], protocol),
                'Evaluation metric settings differ from implementation')
    # Legacy protocols contain the same fixed settings implicitly. Keep every other
    # saved field in the comparison so an unfamiliar override cannot pass silently.
    return {key: value for key, value in protocol.items()
            if key not in ('variants', 'schema_version', 'evaluation')}


def evaluation_metadata(series, configuration, protocol=None):
    """Describe the recorded device and the fixed metric settings used by this evaluator."""
    if protocol is None:
        protocol = read(Path(series)/'test/protocol.json')
    settings = configuration['hagrid']['train']
    return {
        'device': protocol['device'],
        'conditions': protocol['conditions'],
        'inference': {'imgsz': settings['imgsz'], 'batch': settings['batch'], 'half': False,
                      'augment': False, 'workers': 0, 'confidence': .001, 'iou': .7, 'max_det': 300},
        'ap': {'basis': protocol['ap_basis'], 'matching_iou': [.5 + i * .05 for i in range(10)],
               'aggregation': 'mean over four classes and ten IoU thresholds'},
        'precision_recall': {'confidence': .25, 'matching_iou': .5, 'aggregation': 'micro',
                             'matching': 'class-aware greedy IoU'},
        'precision_recall_ultralytics': {'selection': 'validator confidence at maximum mean F1'},
        'confusion_matrix': {'confidence': .25, 'matching_iou': .5, 'matching': 'class-agnostic greedy IoU'},
        'class_results': {'without_condition': 'validation', 'cv': 'held-out fold',
                          'clean_and_corruptions': 'test'},
        'bootstrap': {'paired': True, 'unit': 'canonical CV group', 'interval': 'percentile',
                      'quantiles': [.025, .975], 'quantile_method': 'linear',
                      'scope': 'fixed trained models; does not include training-seed variability'},
    }


def geometry_report(boxes):
    """Describe model/export geometry without sorting, repairing or dropping boxes."""
    array = np.asarray(boxes, dtype=float)
    require(array.size == 0 or (array.ndim == 2 and array.shape[1] == 4), 'Expected Nx4 xyxy boxes')
    array = array.reshape(-1, 4)
    finite = np.isfinite(array).all(axis=1)
    inverted = finite & ((array[:, 2] < array[:, 0]) | (array[:, 3] < array[:, 1]))
    degenerate = finite & ((array[:, 2] == array[:, 0]) | (array[:, 3] == array[:, 1]))
    return {'boxes': len(array), 'nonfinite': int((~finite).sum()),
            'inverted': int(inverted.sum()), 'degenerate': int(degenerate.sum())}


def native_unclipped_boxes(boxes, prepared):
    """Undo LetterBox like pinned Ultralytics scale_boxes, but keep pre-clip values."""
    result = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    ih, iw = prepared['imgsz']; oh, ow = prepared['ori_shape']
    require(min(ih, iw, oh, ow) > 0, 'Invalid image dimensions')
    ratio_pad = prepared.get('ratio_pad')
    if ratio_pad is None:
        gain = min(ih / oh, iw / ow)
        nh, nw = max(round(oh * gain), 1), max(round(ow * gain), 1)
        gy, gx = nh / oh, nw / ow
        px, py = round((iw - nw) / 2 - .1), round((ih - nh) / 2 - .1)
    else:
        (gy, gx), (px, py) = ratio_pad
    require(gx > 0 and gy > 0, 'Invalid LetterBox gain')
    result[:, [0, 2]] = (result[:, [0, 2]] - px) / gx
    result[:, [1, 3]] = (result[:, [1, 3]] - py) / gy
    return result


def export_prediction(pred, prepared, row, scaled):
    def array(value):
        return value.detach().cpu().numpy().copy() if hasattr(value, 'detach') else np.asarray(value).copy()
    raw, clipped = array(pred['bboxes']), array(scaled['bboxes'])
    native = native_unclipped_boxes(raw, prepared)
    geometry = {name: geometry_report(boxes) for name, boxes in
                [('model_input', raw), ('native_unclipped', native), ('native_clipped', clipped)]}
    require(not any(r['nonfinite'] for r in geometry.values()), 'Nonfinite predicted geometry')
    height, width = prepared['ori_shape']; scale = np.array([width, height, width, height])
    confidence, classes = array(pred['conf']), array(pred['cls'])
    require(confidence.ndim == classes.ndim == 1 and len(raw) == len(clipped) == len(confidence) == len(classes)
            and np.isfinite(confidence).all(), 'Malformed prediction')
    require(np.isfinite(classes).all() and np.equal(classes, classes.astype(int)).all() and
            np.isin(classes, range(len(CLASSES))).all() and ((confidence >= 0) & (confidence <= 1)).all(), 'Invalid class/confidence')
    return {'source_id': row['source_id'], 'cv_group_id': row['cv_group_id'],
            'xyxyn': (clipped / scale).tolist(), 'xyxyn_unclipped': (native / scale).tolist(),
            'xyxy_model_input': raw.tolist(), 'model_input_shape': list(prepared['imgsz']),
            'original_size': [width, height], 'class_id': classes.astype(int).tolist(),
            'confidence': confidence.tolist(), 'geometry': geometry,
            'geometry_policy': 'retain_and_flag; never reorder endpoints; AP uses validator TP masks before clipping'}


def verify_ap_records(records, expected_ids, expected_ap):
    """Exact AP from the same validation pass, including tied scores and empty frames."""
    from ultralytics.utils.metrics import ap_per_class
    require(len(records) == len({r['source_id'] for r in records}) and
            {r['source_id'] for r in records} == set(expected_ids), 'Incomplete/duplicate validator TP masks')
    for r in records:
        tp = np.asarray(r['tp'])
        require(tp.shape == (len(r['conf']), 10) and len(r['pred_cls']) == len(r['conf']), 'Malformed AP statistics')
        require(np.isfinite(r['conf']).all(), 'Nonfinite AP confidences')
    joined = [np.concatenate([np.asarray(r[k]) for r in records]) for k in ('tp', 'conf', 'pred_cls', 'target_cls')]
    actual = ap_per_class(*joined)[5]
    np.testing.assert_allclose(actual, expected_ap, atol=1e-12, rtol=1e-12)
    return actual


def attach_validator_capture(validator, records, collected, statistics):
    """Shared training/Test export; observe geometry before scale/clip and exact AP stats."""
    from scripts import experiments as ex
    require(not getattr(validator, '_hagrid_capture_installed', False), 'Duplicate capture callback')
    validator._hagrid_capture_installed = True
    by_stem = {ex.safe_name(r['source_id']): r for r in records}
    original_stats = validator.metrics.update_stats
    def capture_stats(stat):
        row = by_stem[Path(stat['im_name']).stem]
        statistics.append(dict(source_id=row['source_id'], cv_group_id=row['cv_group_id'],
            **{k: np.asarray(stat[k]).copy() for k in ['tp', 'conf', 'pred_cls', 'target_cls']}))
        original_stats(stat)
    validator.metrics.update_stats = capture_stats
    original = validator.update_metrics
    def update(predictions, batch):
        # Capture first: the validator is allowed to modify its input dictionaries.
        exports = []
        for pred, prepared in zip(predictions, validator._prepare_batch(batch)):
            row = by_stem[Path(prepared['im_file']).stem]
            # Do not let an in-place scaling implementation change raw/AP input.
            scaling_input = {k: v.clone() if hasattr(v, 'clone') else v.copy() if isinstance(v, np.ndarray) else v
                             for k, v in pred.items()}
            exports.append(export_prediction(pred, prepared, row, validator.scale_preds(scaling_input, prepared)))
        original(predictions, batch)
        collected.extend(exports)
    validator.update_metrics = update


def collect_predictions(yolo, records, statistics):
    """Use one validator pass for AP, exported boxes, and exact pre-clipping TP masks."""
    collected = []
    def started(validator):
        attach_validator_capture(validator, records, collected, statistics)
    yolo.add_callback('on_val_start',started)
    return collected


def evaluate_finals(output, noise=True, device='0', repeats=2000, finals_only=False):
    from scripts.hagrid import train
    from scripts import experiments as ex, training
    output=new_run_directory(output);manifest=train.completed(output, finals_only=finals_only)  # Test gate before model loading.
    from PIL import ImageOps
    from ultralytics import YOLO
    cfg=manifest['configuration'];catalog,plan=run_data(manifest['data_dir'])
    variants = [j['variant'] for j in manifest['jobs'] if j['fold'] is None]
    by_id={r['source_id']:r for r in catalog}
    truth=[by_id[i] for i in plan['final']['evaluation']]
    require(truth and all(r['split']=='test' and r['source']=='original' for r in truth),'Неверный Test')
    protocol = {'configuration_sha256':manifest['configuration_sha256'],
                'test_ids':plan['final']['evaluation'], 'variants':variants,
                'conditions':[name for name,_ in condition_profile(cfg['robustness'],noise)],
                'device':str(device), 'ap_basis':'validator_tp_masks_before_clipping'}
    test_folder = output/'test'
    protocol.update(schema_version=1, evaluation=evaluation_metadata(output, cfg, protocol))
    if test_folder.exists():
        require((test_folder/'protocol.json').exists(), 'Existing Test has an unknown evaluation protocol')
        saved_protocol = read(test_folder/'protocol.json')
        legacy = {k: v for k, v in protocol.items() if k not in ('schema_version', 'evaluation')}
        require(saved_protocol == protocol or saved_protocol == legacy,
                'Existing Test has a different or unknown evaluation protocol')
        protocol = saved_protocol
    for row in truth:
        if 'sha256' in row:require(sha256(ROOT/row['path'])==row['sha256'],'Изменилось изображение Test')
    test_folder.mkdir(exist_ok=True)
    write_json(test_folder/'protocol.json',protocol)
    settings=cfg['hagrid']['train'];summary={}
    import torch
    torch.set_num_threads(min(3, torch.get_num_threads()))
    for condition,specification in condition_profile(cfg['robustness'],noise):
        summary[condition] = {}
        pending = []
        for variant in variants:
            folder = test_folder/f'{condition}_{variant}'
            if (folder/'completion.json').exists():
                completion = read(folder/'completion.json')
                receipt = read(output/(variant+'_final')/'training.json')
                require(completion['checkpoint_sha256'] == receipt['checkpoint_sha256'], 'Completed checkpoint differs')
                for filename,digest in completion['files'].items():
                    require(sha256(folder/filename) == digest, 'Completed evaluation changed: '+filename)
                summary[condition][variant] = {k:v for k,v in read(folder/'result.json').items()
                    if k not in ['condition','checkpoint_sha256','model_training_performed','ap_basis']}
            else:
                pending.append(variant)
        if not pending:
            summary[condition] = {v:summary[condition][v] for v in variants}
            continue
        workspace=output/'test_runtime'/condition;images=workspace/'images';labels=workspace/'labels'
        images.mkdir(parents=True,exist_ok=True);labels.mkdir(exist_ok=True)
        records=deepcopy(truth);paths=[]
        for row in records:
            source=ROOT/row['path'];stem=ex.safe_name(row['source_id'])
            if specification:
                suffix='.jpg' if 'jpeg_quality' in specification else '.png';source=workspace/(stem+suffix)
                with Image.open(ROOT/row['path']) as opened:
                    changed=corrupt(ImageOps.exif_transpose(opened).convert('RGB'),row['source_id'],specification)
                    changed.save(source,**({'quality':specification['jpeg_quality']} if suffix=='.jpg' else {}))
            link=images/(stem+source.suffix)
            if link.is_symlink(): require(link.resolve()==source.resolve(),'Runtime image link differs')
            else: link.symlink_to(source.resolve())
            ex.write_yolo_label(labels/(stem+'.txt'),row);paths.append(str(link))
        (workspace/'test.txt').write_text('\n'.join(paths)+'\n')
        data=workspace/'test.yaml'
        write_json(data,{'path':str(workspace),'train':[],'val':str(workspace/'test.txt'),
                         'test':str(workspace/'test.txt'),'names':dict(enumerate(CLASSES)),'nc':4})
        for variant in pending:
            folder=output/'test'/f'{condition}_{variant}'
            if folder.exists():
                folder.rename(folder.with_name(folder.name+'_interrupted_'+str(time.time_ns())))
            folder.mkdir()
            receipt=read(output/(variant+'_final')/'training.json')
            checkpoint=output/(variant+'_final')/receipt['checkpoint'];statistics=[];started=time.perf_counter()
            with training.offline_weights():
                model=YOLO(str(checkpoint));collected=collect_predictions(model,records,statistics)
                metrics=model.val(data=str(data),split='test',imgsz=settings['imgsz'],batch=settings['batch'],
                    device=device,half=False,augment=False,workers=0,conf=.001,iou=.7,max_det=300,
                    plots=False,save_json=False,project=str(folder),name='validator',exist_ok=True,verbose=False)
            require(sha256(checkpoint)==receipt['checkpoint_sha256'],'Оценка изменила модель')
            verify_ap_records(statistics, [r['source_id'] for r in truth], metrics.box.all_ap)
            fixed=fixed_recompute(truth,collected)
            p=metrics.results_dict['metrics/precision(B)'];r=metrics.results_dict['metrics/recall(B)']
            result={'variant':variant,'map50_95':float(metrics.box.map),'map50':float(metrics.box.map50),
                **{k:fixed[k] for k in ['precision','recall','f1']},
                **dict(zip(['tp','fp','fn'],fixed['tp_fp_fn'])),'precision_ultralytics':p,'recall_ultralytics':r,
                'f1_ultralytics':2*p*r/(p+r) if p+r else 0,'seconds':time.perf_counter()-started}
            write_json(folder/'ground_truth.json',{'rows':truth,'coordinate_format':'normalized_top_left_xywh'})
            write_jsonl(folder/'predictions.jsonl',collected);write_json(folder/'detection_metrics.json',fixed)
            write_json(folder/'class_ap.json',{'class_ids':metrics.box.ap_class_index.tolist(),
                'ap50':metrics.box.ap50.tolist(),'ap50_95':metrics.box.ap.tolist(),'all_ap':metrics.box.all_ap.tolist()})
            require({r['source_id'] for r in statistics}=={r['source_id'] for r in truth},'Неполные TP-маски')
            save_ap_statistics(folder/'ap_statistics.npz',statistics)
            _,all_ap=ap_from_statistics(folder/'ap_statistics.npz')
            np.testing.assert_allclose(all_ap,metrics.box.all_ap,atol=1e-12,rtol=1e-12)
            write_json(folder/'result.json',dict(result,condition=condition,checkpoint_sha256=receipt['checkpoint_sha256'],
                model_training_performed=False,ap_basis='validator_tp_masks_before_clipping'))
            filenames = ['ground_truth.json','predictions.jsonl','detection_metrics.json','class_ap.json','ap_statistics.npz','result.json']
            write_json(folder/'completion.json', {'checkpoint_sha256':receipt['checkpoint_sha256'],
                'files':{name:sha256(folder/name) for name in filenames}})
            summary[condition][variant]=result
        summary[condition] = {v:summary[condition][v] for v in variants}
    write_json(output/'test/metrics.json',summary)
    write_json(output/'test/evaluation_receipt.json',{'all_training_completed_before_test':not finals_only,
        'all_final_training_completed_before_test':True, 'cv_pending_at_test':finals_only,
        'protocol_frozen_before_test':manifest['configuration_sha256'], 'model_training_performed':False})
    # analyse_run performs the completion/data hash gate before reading exports.
    return analyse_run(output,repeats,finals_only=finals_only)


def analyse_run(output, repeats=2000, finals_only=False):
    from scripts.hagrid import train
    output=new_run_directory(output);manifest=train.completed(output, finals_only=finals_only)
    variants = [j['variant'] for j in manifest['jobs'] if j['fold'] is None]
    evaluation_receipt=read(output/'test/evaluation_receipt.json')
    require(evaluation_receipt['all_training_completed_before_test'] or
            evaluation_receipt.get('all_final_training_completed_before_test'), 'Нет завершённой оценки')
    if evaluation_receipt.get('cv_pending_at_test'):
        require(evaluation_receipt['protocol_frozen_before_test']==manifest['configuration_sha256'], 'Protocol changed after Test')
    folder=output/'analysis';folder.mkdir(exist_ok=True);summary=read(output/'test/metrics.json')
    cv=[];validation=[];epochs=[];costs=[];classes=[];ap_rows=[];models={}
    for job in manifest['jobs']:
        if finals_only and job['fold'] is not None:continue
        h=read(output/job['name']/'history.json');last=h['epochs'][-1];ap=np.asarray(last['class_ap'])
        row=dict(variant=job['variant'],run=job['name'],fold=job['fold'],map50_95=float(ap.mean()),map50=float(ap[:,0].mean()))
        (cv if job['fold'] is not None else validation).append(row)
        for entry in h['epochs']:
            values=np.asarray(entry['class_ap']);epochs.append(dict(run=job['name'],variant=job['variant'],fold=job['fold'],
                epoch=entry['epoch'],map50_95_full=float(values.mean()),map50_full=float(values[:,0].mean()),
                optimizer_updates_cumulative=entry['optimizer_updates'],**entry['loss'],
                **{k:v for k,v in entry['metrics'].items() if k.startswith('val/')},
                **{k:entry[k] for k in ['train_seconds','validation_seconds']}))
        costs.append(dict(variant=job['variant'],run=job['name'],fold=job['fold'],train_seconds=sum(e['train_seconds'] for e in h['epochs']),
            validation_seconds=sum(e['validation_seconds'] for e in h['epochs']),accounted_process_seconds=h['process_seconds'],
            optimizer_updates=last['optimizer_updates'],processed_examples=last['processed_examples'],
            peak_ram_gib=h['peak_ram_bytes']/2**30,peak_vram_allocated_gib=h['peak_vram_bytes']/2**30))
    for variant in variants:
        path=output/'test'/f'clean_{variant}'/'ap_statistics.npz';models[variant]=load_ap_groups(path)
        ids,ap=ap_from_statistics(path);archived=summary['clean'][variant]['map50_95']
        ap_rows.append(dict(variant=variant,archived_map50_95=archived,reconstructed_map50_95=float(ap.mean()),
            reconstructed_map50=float(ap[:,0].mean()),difference_pp=100*(ap.mean()-archived),ap_basis='validator_tp_masks'))
        for cls,values in zip(ids,ap):
            classes.append(dict(variant=variant,split='test',**{'class':CLASSES[int(cls)]},ap50=values[0],ap50_95=values.mean()))
    keys,draws,scores=bootstrap_selected_ap(models,repeats=repeats,seed=manifest['configuration']['seed'])
    intervals=paired_intervals(scores,{v:summary['clean'][v]['map50_95'] for v in variants})
    intervals['archived_delta_pp']=intervals.delta_pp;intervals['contains_zero']=intervals.effect.eq('uncertain')
    intervals.to_csv(folder/'bootstrap_intervals.csv',index=False)
    pd.DataFrame(scores,columns=variants).to_csv(folder/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(folder/'bootstrap_samples.npz',groups=np.array(keys),draws=draws)
    robust=[dict(r,condition=condition,**degradation(summary['clean'][v]['map50_95'],r['map50_95']))
            for condition,rows in summary.items() for v,r in rows.items()]
    for name,rows in [('cv_runs',cv),('final_validation',validation),('epoch_metrics',epochs),('computational_costs',costs),
                      ('per_class',classes),('ap_reconstruction',ap_rows),('robustness',robust),('test_models',list(summary['clean'].values()))]:
        save_table(folder/f'{name}.csv',rows,columns=['run','variant','fold','map50_95'] if not rows else None)
    write_json(folder/'analysis.json',{'dataset':'hagrid','source':str(output),'repeats':repeats,
        'data_version':manifest.get('data_version'),'group_registry_sha256':manifest.get('group_registry_sha256'),
        'cv_protocol':manifest.get('cv_protocol'),'final_protocol':manifest.get('final_protocol'),
        'purpose':manifest['configuration'].get('purpose','research_repeat'),'predictions':'new_run_only',
        'finals_only':finals_only,'ap_basis':'validator_tp_masks'})
    return folder


def bootstrap_selected_ap(models, repeats=2000, seed=SEED):
    """One group draw per repeat, shared by every model, including isolated F."""
    names = list(models)
    if names == list('ABCDE'):
        return bootstrap_ap(models, repeats=repeats, seed=seed)
    require(names in [list('ABCDE'), list('ABCDEF'), ['F']], 'Expected A–E, A–F or F')
    keys = sorted(models[names[0]])
    require(keys and all(sorted(models[v]) == keys for v in names), 'Unpaired bootstrap groups')
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(repeats, len(keys)))
    scores = np.asarray([[resampled_ap(models[v], [keys[j] for j in draw]).mean()
                          for v in names] for draw in draws])
    return keys, draws, scores
