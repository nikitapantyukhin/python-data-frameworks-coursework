"""Оценка новых детекторов; отдельный анализ архивного экспорта после clipping."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from copy import deepcopy
import gzip, hashlib, json, time
import numpy as np
import pandas as pd
from PIL import Image
from scripts.common import (ROOT, SEED, CLASSES, require, read, read_jsonl, write_json,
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


def collect_predictions(yolo, records, statistics):
    """Use one validator pass for AP, exported boxes, and exact pre-clipping TP masks."""
    from scripts import experiments as ex
    collected=[];by_stem={ex.safe_name(r['source_id']):r for r in records}
    def started(validator):
        original_stats=validator.metrics.update_stats
        def capture_stats(stat):
            row=by_stem[Path(stat['im_name']).stem]
            statistics.append(dict(source_id=row['source_id'],cv_group_id=row['cv_group_id'],
                **{k:np.asarray(stat[k]).copy() for k in ['tp','conf','pred_cls','target_cls']}))
            original_stats(stat)
        validator.metrics.update_stats=capture_stats
        original=validator.update_metrics
        def update(predictions,batch):
            original(predictions,batch)
            for pred,prepared in zip(predictions,validator._prepare_batch(batch)):
                scaled=validator.scale_preds(pred,prepared);height,width=prepared['ori_shape']
                row=by_stem[Path(prepared['im_file']).stem]
                normalized=scaled['bboxes'].detach().cpu()/scaled['bboxes'].new_tensor([width,height,width,height]).cpu()
                collected.append({'source_id':row['source_id'],'cv_group_id':row['cv_group_id'],
                    'xyxyn':normalized.tolist(),'class_id':scaled['cls'].int().cpu().tolist(),
                    'confidence':scaled['conf'].cpu().tolist()})
        validator.update_metrics=update
    yolo.add_callback('on_val_start',started)
    return collected


def evaluate_finals(output, noise=True, device='0', repeats=2000):
    from scripts.hagrid import train
    from scripts import experiments as ex, training
    output=new_run_directory(output);manifest=train.completed(output)  # Test gate before model loading.
    from PIL import ImageOps
    from ultralytics import YOLO
    cfg=manifest['configuration'];catalog,plan=run_data(manifest['data_dir'])
    by_id={r['source_id']:r for r in catalog}
    truth=[by_id[i] for i in plan['final']['evaluation']]
    require(truth and all(r['split']=='test' and r['source']=='original' for r in truth),'Неверный Test')
    require(not (output/'test').exists(),'Оценка Test уже существует; используйте её анализ или новый запуск')
    for row in truth:
        if 'sha256' in row:require(sha256(ROOT/row['path'])==row['sha256'],'Изменилось изображение Test')
    (output/'test').mkdir();settings=cfg['hagrid']['train'];summary={}
    for condition,specification in condition_profile(cfg['robustness'],noise):
        workspace=output/'test_runtime'/condition;images=workspace/'images';labels=workspace/'labels'
        images.mkdir(parents=True);labels.mkdir()
        records=deepcopy(truth);paths=[]
        for row in records:
            source=ROOT/row['path'];stem=ex.safe_name(row['source_id'])
            if specification:
                suffix='.jpg' if 'jpeg_quality' in specification else '.png';source=workspace/(stem+suffix)
                with Image.open(ROOT/row['path']) as opened:
                    changed=corrupt(ImageOps.exif_transpose(opened).convert('RGB'),row['source_id'],specification)
                    changed.save(source,**({'quality':specification['jpeg_quality']} if suffix=='.jpg' else {}))
            link=images/(stem+source.suffix);link.symlink_to(source.resolve())
            ex.write_yolo_label(labels/(stem+'.txt'),row);paths.append(str(link))
        (workspace/'test.txt').write_text('\n'.join(paths)+'\n')
        data=workspace/'test.yaml'
        write_json(data,{'path':str(workspace),'train':[],'val':str(workspace/'test.txt'),
                         'test':str(workspace/'test.txt'),'names':dict(enumerate(CLASSES)),'nc':4})
        summary[condition]={}
        for variant in 'ABCDE':
            folder=output/'test'/f'{condition}_{variant}';folder.mkdir()
            receipt=read(output/(variant+'_final')/'training.json')
            checkpoint=output/(variant+'_final')/receipt['checkpoint'];statistics=[];started=time.perf_counter()
            with training.offline_weights():
                model=YOLO(str(checkpoint));collected=collect_predictions(model,records,statistics)
                metrics=model.val(data=str(data),split='test',imgsz=settings['imgsz'],batch=settings['batch'],
                    device=device,half=False,augment=False,workers=0,conf=.001,iou=.7,max_det=300,
                    plots=False,save_json=False,project=str(folder),name='validator',exist_ok=True,verbose=False)
            require(sha256(checkpoint)==receipt['checkpoint_sha256'],'Оценка изменила модель')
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
            summary[condition][variant]=result
    write_json(output/'test/metrics.json',summary)
    write_json(output/'test/evaluation_receipt.json',{'all_training_completed_before_test':True,'model_training_performed':False})
    train.completed(output)
    return analyse_run(output,repeats)


def analyse_run(output, repeats=2000):
    from scripts.hagrid import train
    output=new_run_directory(output);manifest=train.completed(output)
    require(read(output/'test/evaluation_receipt.json')['all_training_completed_before_test'],'Нет завершённой оценки')
    folder=output/'analysis';folder.mkdir(exist_ok=True);summary=read(output/'test/metrics.json')
    cv=[];validation=[];epochs=[];costs=[];classes=[];ap_rows=[];models={}
    for job in manifest['jobs']:
        h=read(output/job['name']/'history.json');last=h['epochs'][-1];ap=np.asarray(last['class_ap'])
        row=dict(variant=job['variant'],run=job['name'],fold=job['fold'],map50_95=float(ap.mean()),map50=float(ap[:,0].mean()))
        (cv if job['fold'] is not None else validation).append(row)
        for entry in h['epochs']:
            values=np.asarray(entry['class_ap']);epochs.append(dict(run=job['name'],variant=job['variant'],fold=job['fold'],
                epoch=entry['epoch'],map50_95_full=float(values.mean()),map50_full=float(values[:,0].mean()),
                optimizer_updates_cumulative=entry['optimizer_updates'],**entry['loss'],
                **{k:entry[k] for k in ['train_seconds','validation_seconds']}))
        costs.append(dict(variant=job['variant'],run=job['name'],fold=job['fold'],train_seconds=sum(e['train_seconds'] for e in h['epochs']),
            validation_seconds=sum(e['validation_seconds'] for e in h['epochs']),accounted_process_seconds=h['process_seconds'],
            optimizer_updates=last['optimizer_updates'],processed_examples=last['processed_examples'],
            peak_ram_gib=h['peak_ram_bytes']/2**30,peak_vram_allocated_gib=h['peak_vram_bytes']/2**30))
    for variant in 'ABCDE':
        path=output/'test'/f'clean_{variant}'/'ap_statistics.npz';models[variant]=load_ap_groups(path)
        ids,ap=ap_from_statistics(path);archived=summary['clean'][variant]['map50_95']
        ap_rows.append(dict(variant=variant,archived_map50_95=archived,reconstructed_map50_95=float(ap.mean()),
            reconstructed_map50=float(ap[:,0].mean()),difference_pp=100*(ap.mean()-archived),ap_basis='validator_tp_masks'))
        for cls,values in zip(ids,ap):
            classes.append(dict(variant=variant,split='test',**{'class':CLASSES[int(cls)]},ap50=values[0],ap50_95=values.mean()))
    keys,draws,scores=bootstrap_ap(models,repeats=repeats,seed=manifest['configuration']['seed'])
    intervals=paired_intervals(scores,{v:summary['clean'][v]['map50_95'] for v in 'ABCDE'})
    intervals['archived_delta_pp']=intervals.delta_pp;intervals['contains_zero']=intervals.effect.eq('uncertain')
    intervals.to_csv(folder/'bootstrap_intervals.csv',index=False)
    pd.DataFrame(scores,columns=list('ABCDE')).to_csv(folder/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(folder/'bootstrap_samples.npz',groups=np.array(keys),draws=draws)
    robust=[dict(r,condition=condition,**degradation(summary['clean'][v]['map50_95'],r['map50_95']))
            for condition,rows in summary.items() for v,r in rows.items()]
    for name,rows in [('cv_runs',cv),('final_validation',validation),('epoch_metrics',epochs),('computational_costs',costs),
                      ('per_class',classes),('ap_reconstruction',ap_rows),('robustness',robust),('test_models',list(summary['clean'].values()))]:
        save_table(folder/f'{name}.csv',rows,columns=['run','variant','fold','map50_95'] if not rows else None)
    write_json(folder/'analysis.json',{'dataset':'hagrid','source':str(output),'repeats':repeats,
        'purpose':manifest['configuration'].get('purpose','research_repeat'),'predictions':'new_run_only','ap_basis':'validator_tp_masks'})
    return folder
