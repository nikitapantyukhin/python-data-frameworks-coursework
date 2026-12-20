"""Обучение YOLO26n с нуля: только явный запуск, новые каталоги и фиксированная конфигурация."""
from __future__ import annotations

from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
from scripts import experiments as ex, training
from scripts.common import (ROOT, CLASSES, require, read, write_json, write_jsonl,
                            sha256, new_run_directory, run_data, data_identity)

def configuration():
    cfg=read(ROOT/'configs/main_experiment.json')
    return {'epochs':cfg['epochs'],'seed':cfg['seed'],'checkpoint':'last_epoch','robustness':cfg['robustness'],
            'hagrid':{'yaml':cfg['model'],'train':cfg['train']}}


def require_ready_data(data):
    """Dispatch independent protocols; never relax the strict v2 quotas."""
    from scripts.hagrid import protocol
    if read(Path(data)/'plan.json').get('data_version') in ('hagrid_v2_mixed', 'hagrid_v2_mixed_pseudo'):
        from scripts.hagrid import mixed
        return mixed.require_ready(data)
    return protocol.require_ready(data)


def prepare_series(output, data=None, config=None, variants=None):
    from scripts.hagrid import protocol
    output=new_run_directory(output);data=Path(data or protocol.DEFAULT).resolve()
    require(not (output/'series.json').exists(),'Серия уже подготовлена')
    catalog,plan=run_data(data)
    cfg=config or configuration()
    require(cfg['hagrid']['yaml']=='yolo26n.yaml', 'This protocol fixes the architecture to yolo26n.yaml')
    technical = cfg.get('purpose') == 'technical_test' and all(r['source_id'].startswith('smoke_hagrid_') for r in catalog)
    if not technical:
        require_ready_data(data)
    scopes=[(None,plan['final'])]+[(s['fold'],s) for s in plan['cv']]
    for _,scope in scopes:ex.audit_scope(catalog,scope,'hagrid')
    variants = list(variants if variants is not None else plan.get('training_variants', 'ABCDE'))
    require(variants and len(variants) == len(set(variants)) and
            all(v in scope['variants'] for _, scope in scopes for v in variants), 'Invalid selected variants')
    if plan.get('training_variants') == ['F']:
        require(variants == ['F'], 'The F extension permits only F training')
    manifest={'dataset':'hagrid','configuration':cfg,'data_dir':str(data),'data_identity':data_identity(data),
        'data_version':plan.get('data_version'),'group_registry_sha256':plan.get('group_registry_sha256'),
        'annotation_mode':plan.get('annotation_mode'),'cv_protocol':plan.get('cv_protocol'),
        'final_protocol':plan.get('final_protocol'),
        'configuration_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        'jobs':[{'variant':v,'fold':fold,'name':f'{v}_cv{fold}' if fold else v+'_final'} for fold,_ in scopes for v in variants]}
    write_json(output/'series.json',manifest)
    if plan.get('training_variants') == ['F']:
        write_json(output/'initial_final.json', {'seed':cfg['seed'],
            'initial_state_sha256':plan['f_extension']['initial_state_sha256']})
    return manifest


def checked_series(output):
    output=new_run_directory(output);manifest=read(output/'series.json')
    require(data_identity(manifest['data_dir'])==manifest['data_identity'],'Изменились данные серии')
    digest=hashlib.sha256(json.dumps(manifest['configuration'],sort_keys=True).encode()).hexdigest()
    require(digest==manifest['configuration_sha256'],'Изменилась конфигурация серии')
    catalog,plan=run_data(manifest['data_dir'])
    technical = manifest['configuration'].get('purpose') == 'technical_test' and all(r['source_id'].startswith('smoke_hagrid_') for r in catalog)
    if not technical:
        require_ready_data(manifest['data_dir'])
        require(manifest.get('group_registry_sha256') == plan['group_registry_sha256'], 'Устаревшие CV-группы серии')
    if plan.get('training_variants') == ['F']:
        expected = [{'variant':'F', 'fold':f, 'name':f'F_cv{f}' if f else 'F_final'}
                    for f in [None, *[s['fold'] for s in plan['cv']]]]
        require(manifest['jobs'] == expected, 'The F series must contain exactly six F jobs')
    return manifest


def completed(output, finals_only=False):
    output=Path(output);manifest=checked_series(output)
    for job in manifest['jobs']:
        if finals_only and job['fold'] is not None:continue
        folder=output/job['name'];receipt=read(folder/'training.json');history=read(folder/'history.json')
        require(receipt['status']==history['status']=='completed','Модель не завершена')
        require(receipt['configuration_sha256']==manifest['configuration_sha256'],'Другие параметры модели')
        require(receipt['variant']==job['variant'] and receipt['fold']==job['fold'],'Другая модель/фолд')
        require(len(history['epochs'])==manifest['configuration']['epochs'],'Неполный бюджет эпох')
        require(sha256(folder/receipt['checkpoint'])==receipt['checkpoint_sha256'],'Изменился checkpoint')
        require(sha256(folder/'history.json')==receipt['history_sha256'],'Изменилась история обучения')
    return manifest


def validate_imported_history(history, job, configuration, plan):
    """Check a received run against the frozen scope, independently of file hashes."""
    require(history['status'] == 'completed', 'Incomplete training history')
    require([e['epoch'] for e in history['epochs']] == list(range(1, configuration['epochs'] + 1)),
            'Incomplete epochs')
    if job['fold'] is None:
        scope = plan['final']
        evaluation = scope['validation']
    else:
        scopes = [scope for scope in plan['cv'] if scope['fold'] == job['fold']]
        require(len(scopes) == 1, 'Unknown history fold')
        scope = scopes[0]
        evaluation = scope['evaluation']
    require(history['train_ids'] == scope['variants'][job['variant']], 'History Train differs from frozen plan')
    require(history['evaluation_ids'] == evaluation, 'History evaluation differs from frozen plan')
    require(history['test_used'] is False, 'History used Test during training')
    require(history['initial_state_sha256'] == plan['f_extension']['initial_state_sha256'],
            'History initial state differs from frozen plan')
    expected = dict(configuration['hagrid']['train'], seed=configuration['seed'], epochs=configuration['epochs'],
                    model=configuration['hagrid']['yaml'])
    actual = history['configuration']
    require(all(key in actual and actual[key] == value for key, value in expected.items()),
            'History training parameters differ from frozen configuration')


def run_one(variant, fold, output, device='0', data=None):
    import torch
    started=time.perf_counter();output=new_run_directory(output)
    if not (output/'series.json').exists():prepare_series(output,data=data)
    manifest=checked_series(output);cfg=manifest['configuration'];catalog,plan=run_data(manifest['data_dir'])
    require(any(j['variant'] == variant and j['fold'] == fold for j in manifest['jobs']), 'Job is not in this series')
    if data is not None:require(Path(data).resolve()==Path(manifest['data_dir']).resolve(),'Data differs from prepared series')
    available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    torch.set_num_threads(cfg.get('cpu_threads', min(5, available_cpus)))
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
    model=training.fresh_yolo(cfg['seed'])
    reference=output/(f'initial_cv{fold}.json' if fold else 'initial_final.json')
    state=training.attach_yolo_logging(model,folder,initialization_reference=reference)
    state.update(train_ids=[r['source_id'] for r in train],evaluation_ids=[r['source_id'] for r in evaluation],test_used=False)
    from scripts.hagrid.evaluate import attach_validator_capture, verify_ap_records
    from scripts.metrics import save_ap_statistics
    epoch_predictions=[];epoch_statistics=[];base=training.fixed_epoch_trainer();timing={}
    def sync():
        if str(device)!='cpu' and torch.cuda.is_available():torch.cuda.synchronize()
    def epoch_started(trainer):
        sync();timing['begin']=time.perf_counter()
    def train_ended(trainer):
        sync();timing['train_seconds']=time.perf_counter()-timing['begin']
    model.add_callback('on_train_epoch_start',epoch_started)
    model.add_callback('on_train_epoch_end',train_ended)
    class ResearchTrainer(base):
        def build_optimizer(self,model,name='auto',lr=.001,momentum=.9,decay=1e-5,iterations=1e5):
            return super().build_optimizer(model,name,lr,momentum,self.args.weight_decay,iterations)
        def get_validator(self):
            validator=super().get_validator();validator.args.conf=.001;validator.args.iou=.7;validator.args.max_det=300
            attach_validator_capture(validator,evaluation,epoch_predictions,epoch_statistics)
            return validator
        def validate(self):
            epoch_predictions.clear();epoch_statistics.clear()
            sync();begin=time.perf_counter();result=super().validate();sync()
            timing['validation_seconds']=time.perf_counter()-begin
            return result
    def save_epoch(trainer):
        metrics=trainer.validator.metrics.box
        verify_ap_records(epoch_statistics,[r['source_id'] for r in evaluation],metrics.all_ap)
        (folder/'epoch_statistics').mkdir(exist_ok=True)
        save_ap_statistics(folder/'epoch_statistics'/f'epoch_{trainer.epoch+1:03d}.npz',epoch_statistics)
        state['epochs'][-1]['class_ap']=metrics.all_ap.tolist()
        state['epochs'][-1]['class_ids']=metrics.ap_class_index.tolist()
        state['epochs'][-1].update(train_seconds=timing['train_seconds'],validation_seconds=timing['validation_seconds'])
        write_jsonl(folder/'epoch_predictions'/f'epoch_{trainer.epoch+1:03d}.jsonl',epoch_predictions)
        write_json(folder/'history.json',state)
    model.add_callback('on_fit_epoch_end',save_epoch)
    kwargs=training.yolo_train_kwargs(data,cfg['seed'],cfg)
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

def run_series(output,device='0',data=None):
    output=new_run_directory(output)
    manifest=checked_series(output) if (output/'series.json').exists() else prepare_series(output,data=data)
    if data is not None:require(Path(data).resolve()==Path(manifest['data_dir']).resolve(),'Data differs from prepared series')
    for job in manifest['jobs']:
        cmd=[sys.executable,'-m','scripts.hagrid.train','--run','--variant',job['variant'],'--output',str(output),'--device',device]
        if job['fold'] is not None:cmd+=['--fold',str(job['fold'])]
        subprocess.run(cmd,cwd=ROOT,check=True)
    completed(output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--variant',choices=list('ABCDEF'),default='A')
    parser.add_argument('--fold',type=int,choices=range(1,6));parser.add_argument('--output',type=Path);parser.add_argument('--device',default='0')
    parser.add_argument('--data',type=Path,help='Versioned ready HaGRID data directory; default is hagrid_v2')
    args=parser.parse_args()
    if not args.run:print(json.dumps(configuration(),ensure_ascii=False,indent=2));return
    require(args.output is not None,'Укажите новый --output')
    run_one(args.variant,args.fold,args.output,args.device,data=args.data)

if __name__=='__main__':main()
