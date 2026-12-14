"""Обучение YOLO26n с нуля: только явный запуск, новые каталоги и фиксированная конфигурация."""
from __future__ import annotations

from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
from scripts import experiments as ex, training
from scripts.common import (ROOT, SEED, CLASSES, require, read, write_json, write_jsonl,
                            sha256, new_run_directory, run_data, data_identity)

def configuration():
    cfg=read(ROOT/'configs/main_experiment.json')
    return {'epochs':cfg['epochs'],'seed':cfg['seed'],'checkpoint':'last_epoch','robustness':cfg['robustness'],
            'hagrid':{'yaml':cfg['model'],'train':cfg['train']}}


def prepare_series(output, data=None, config=None):
    output=new_run_directory(output);data=Path(data or ROOT/'data/processed/experiments/hagrid').resolve()
    require(not (output/'series.json').exists(),'Серия уже подготовлена')
    catalog,plan=run_data(data)
    scopes=[(s['fold'],s) for s in plan['cv']]+[(None,plan['final'])]
    for _,scope in scopes:ex.audit_scope(catalog,scope,'hagrid')
    cfg=config or configuration()
    manifest={'dataset':'hagrid','configuration':cfg,'data_dir':str(data),'data_identity':data_identity(data),
        'configuration_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        'jobs':[{'variant':v,'fold':fold,'name':f'{v}_cv{fold}' if fold else v+'_final'} for fold,_ in scopes for v in 'ABCDE']}
    write_json(output/'series.json',manifest)
    return manifest


def checked_series(output):
    output=new_run_directory(output);manifest=read(output/'series.json')
    require(data_identity(manifest['data_dir'])==manifest['data_identity'],'Изменились данные серии')
    digest=hashlib.sha256(json.dumps(manifest['configuration'],sort_keys=True).encode()).hexdigest()
    require(digest==manifest['configuration_sha256'],'Изменилась конфигурация серии')
    return manifest


def completed(output):
    output=Path(output);manifest=checked_series(output)
    for job in manifest['jobs']:
        folder=output/job['name'];receipt=read(folder/'training.json');history=read(folder/'history.json')
        require(receipt['status']==history['status']=='completed','Модель не завершена')
        require(receipt['configuration_sha256']==manifest['configuration_sha256'],'Другие параметры модели')
        require(receipt['variant']==job['variant'] and receipt['fold']==job['fold'],'Другая модель/фолд')
        require(len(history['epochs'])==manifest['configuration']['epochs'],'Неполный бюджет эпох')
        require(sha256(folder/receipt['checkpoint'])==receipt['checkpoint_sha256'],'Изменился checkpoint')
        require(sha256(folder/'history.json')==receipt['history_sha256'],'Изменилась история обучения')
    return manifest

def run_one(variant, fold, output, device='0'):
    import torch
    started=time.perf_counter();output=new_run_directory(output)
    if not (output/'series.json').exists():prepare_series(output)
    manifest=checked_series(output);cfg=manifest['configuration'];catalog,plan=run_data(manifest['data_dir'])
    torch.set_num_threads(cfg.get('cpu_threads',min(5,len(os.sched_getaffinity(0)))))
    scope=plan['final'] if fold is None else next(s for s in plan['cv'] if s['fold']==fold)
    ex.audit_scope(catalog,scope,'hagrid')
    by_id={r['source_id']:r for r in catalog}
    train=[by_id[i] for i in scope['variants'][variant]]
    evaluation=[by_id[i] for i in (scope['validation'] if fold is None else scope['evaluation'])]
    require(not any(r['split']=='test' for r in train+evaluation),'Test запрещён в обучении')
    name=f'{variant}_cv{fold}' if fold else variant+'_final';folder=output/name
    require(not folder.exists(),'Нужен новый каталог, чтобы сохранить прежние веса')
    folder.mkdir(parents=True)
    image_root=output/'shared/images'
    image_root.mkdir(parents=True,exist_ok=True)
    for row in train+evaluation:
        stem=ex.safe_name(row['source_id'])
        link=image_root/(stem+Path(row['path']).suffix)
        if not link.exists():link.symlink_to(ROOT/row['path'])
        ex.write_yolo_label(output/'shared/labels'/(stem+'.txt'),row)
    for split,records in [('train',train),('validation',evaluation)]:
        paths=[image_root/(ex.safe_name(r['source_id'])+Path(r['path']).suffix) for r in records]
        require(all(p.exists() for p in paths),'Отсутствуют локальные изображения')
        (folder/f'{split}.txt').write_text(''.join(str(p)+'\n' for p in paths))
    data=folder/'data.yaml'
    write_json(data,{'path':str(folder),'train':str(folder/'train.txt'),'val':str(folder/'validation.txt'),'names':dict(enumerate(CLASSES)),'nc':4})
    model=training.fresh_yolo(SEED)
    reference=output/(f'initial_cv{fold}.json' if fold else 'initial_final.json')
    state=training.attach_yolo_logging(model,folder,initialization_reference=reference)
    state.update(train_ids=[r['source_id'] for r in train],evaluation_ids=[r['source_id'] for r in evaluation],test_used=False)
    epoch_predictions=[];base=training.fixed_epoch_trainer();timing={}
    def sync():
        if str(device)!='cpu' and torch.cuda.is_available():torch.cuda.synchronize()
    def epoch_started(trainer):
        sync();timing['begin']=time.perf_counter()
    def train_ended(trainer):
        sync();timing['train_seconds']=time.perf_counter()-timing['begin']
    model.add_callback('on_train_epoch_start',epoch_started)
    model.add_callback('on_train_epoch_end',train_ended)
    evaluation_by_stem={ex.safe_name(r['source_id']):r for r in evaluation}
    class ResearchTrainer(base):
        def build_optimizer(self,model,name='auto',lr=.001,momentum=.9,decay=1e-5,iterations=1e5):
            return super().build_optimizer(model,name,lr,momentum,self.args.weight_decay,iterations)
        def get_validator(self):
            validator=super().get_validator();validator.args.conf=.001;validator.args.iou=.7;validator.args.max_det=300
            update=validator.update_metrics
            def capture(preds,batch):
                update(preds,batch)
                for pred,prepared in zip(preds,validator._prepare_batch(batch)):
                    native=validator.scale_preds(pred,prepared)
                    row=evaluation_by_stem[Path(prepared['im_file']).stem]
                    height,width=prepared['ori_shape']
                    epoch_predictions.append({'source_id':row['source_id'],'cv_group_id':row['cv_group_id'],
                        'xyxyn':(native['bboxes']/native['bboxes'].new_tensor([width,height,width,height])).cpu().tolist(),
                        'class_id':native['cls'].int().cpu().tolist(),'confidence':native['conf'].cpu().tolist()})
            validator.update_metrics=capture
            return validator
        def validate(self):
            epoch_predictions.clear()
            sync();begin=time.perf_counter();result=super().validate();sync()
            timing['validation_seconds']=time.perf_counter()-begin
            return result
    def save_epoch(trainer):
        metrics=trainer.validator.metrics.box
        state['epochs'][-1]['class_ap']=metrics.all_ap.tolist()
        state['epochs'][-1]['class_ids']=metrics.ap_class_index.tolist()
        state['epochs'][-1].update(train_seconds=timing['train_seconds'],validation_seconds=timing['validation_seconds'])
        write_jsonl(folder/'epoch_predictions'/f'epoch_{trainer.epoch+1:03d}.jsonl',epoch_predictions)
        write_json(folder/'history.json',state)
    model.add_callback('on_fit_epoch_end',save_epoch)
    kwargs=training.yolo_train_kwargs(data,SEED,cfg)
    kwargs.update(device=device,project=str(output),name=name,exist_ok=True)
    with training.offline_weights():model.train(trainer=ResearchTrainer,**kwargs)
    require(len(state['epochs'])==cfg['epochs'],'Неполный бюджет эпох')
    state.update(status='completed',process_seconds=time.perf_counter()-started)
    write_json(folder/'history.json',state)
    checkpoint=Path(model.trainer.last)
    write_json(folder/'training.json',{'status':'completed','variant':variant,'fold':fold,
        'configuration_sha256':manifest['configuration_sha256'],'checkpoint':str(checkpoint.relative_to(folder)),
        'checkpoint_sha256':sha256(checkpoint),'history_sha256':sha256(folder/'history.json')})
    return model.trainer.last

def run_series(output,device='0'):
    output=new_run_directory(output)
    manifest=checked_series(output) if (output/'series.json').exists() else prepare_series(output)
    for job in manifest['jobs']:
        cmd=[sys.executable,'-m','scripts.hagrid.train','--run','--variant',job['variant'],'--output',str(output),'--device',device]
        if job['fold'] is not None:cmd+=['--fold',str(job['fold'])]
        subprocess.run(cmd,cwd=ROOT,check=True)
    completed(output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--variant',choices=list('ABCDE'),default='A')
    parser.add_argument('--fold',type=int,choices=range(1,6));parser.add_argument('--output',type=Path);parser.add_argument('--device',default='0')
    args=parser.parse_args()
    if not args.run:print(json.dumps(configuration(),ensure_ascii=False,indent=2));return
    require(args.output is not None,'Укажите новый --output')
    run_one(args.variant,args.fold,args.output,args.device)

if __name__=='__main__':main()
