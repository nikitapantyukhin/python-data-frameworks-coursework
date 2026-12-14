"""Оценка новых моделей и отдельный анализ сохранённых текстовых предсказаний."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
import joblib
import pandas as pd
import numpy as np
from scripts.common import ROOT, SEED, require, read, write_json, save_table, new_run_directory
from scripts import experiments as ex
from scripts.metrics import text_metrics, bootstrap_f1, paired_intervals, flatten_text_metrics, degradation
def distort(text, source_id, operation, fraction, seed):
    """Fixed per-ID corruptions, independent of model, variant and iteration order."""
    digest = hashlib.sha256(f'{seed}:{source_id}:{operation}:{fraction}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    if operation == 'token_deletion':
        tokens = text.split()
        count = round(len(tokens) * fraction)
        removed = set(rng.choice(len(tokens), count, replace=False).tolist()) if count else set()
        return ' '.join(token for i, token in enumerate(tokens) if i not in removed)
    ex.require(operation == 'character_typo', 'unknown text distortion')
    # Replace selected letters by the next letter on their keyboard row.
    rows = ['йцукенгшщзхъ', 'фывапролджэ', 'ячсмитьбю', 'qwertyuiop', 'asdfghjkl', 'zxcvbnm']
    mapping = {c: row[(i + 1) % len(row)] for row in rows for i, c in enumerate(row)}
    mapping['ё'] = 'й'
    positions = [i for i, c in enumerate(text) if c.lower() in mapping]
    count = round(len(positions) * fraction)
    selected = rng.choice(positions, count, replace=False) if count else []
    chars = list(text)
    for i in selected:
        replacement = mapping[chars[i].lower()]
        chars[i] = replacement.upper() if chars[i].isupper() else replacement
    return ''.join(chars)

def predictions(variant, source=None):
    path=Path(source)/'test'/f'clean_{variant}.npz' if source is not None else ROOT/f'results/fastfood/predictions/test_{variant}.npz'
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}

def test_metrics():
    return {v:text_metrics(predictions(v)['labels'],predictions(v)['probabilities']) for v in 'ABCDE'}

def bootstrap(repeats=2000, source=None):
    values=[predictions(v,source) for v in 'ABCDE'];first=values[0]
    for other in values[1:]:
        for key in ['source_ids','group_ids','labels']:np.testing.assert_array_equal(first[key],other[key])
    _,_,scores=bootstrap_f1(first['labels'],[v['probabilities'] for v in values],first['group_ids'],repeats=repeats)
    points={v:text_metrics(values[i]['labels'],values[i]['probabilities'])['f1_macro'] for i,v in enumerate('ABCDE')}
    return paired_intervals(scores,points)


def evaluate_finals(output, noise=True, repeats=2000):
    """Evaluate newly trained last models, after the complete series passes its gate."""
    from scripts.fastfood import train
    output=new_run_directory(output)
    manifest=train.checked_series(output)
    train.completed(output,manifest)  # No Test transform or model loading before this gate.
    destination=output/'test'
    require(not destination.exists(),'Каталог Test уже существует; используйте завершённую оценку или новый запуск')
    catalog,plan=train.series_data(output);by_id={r['source_id']:r for r in catalog}
    rows=[by_id[i] for i in plan['final']['evaluation']]
    require(rows and all(r['split']=='test' and r['source']=='original' for r in rows),'Неверный Test')
    cfg=manifest['configuration'];settings=cfg['robustness']['fastfood']
    conditions=[('clean',None,0)]
    if noise:
        conditions += [(f'{operation}_{fraction}',operation,fraction)
            for operation,fractions in [('character_typo',settings['character_typo_fraction']),
                                         ('token_deletion',settings['token_deletion_fraction'])] for fraction in fractions]
    destination.mkdir();summary={};started=time.perf_counter()
    for name,operation,fraction in conditions:
        texts=[r['text'] if operation is None else distort(r['text'],r['source_id'],operation,fraction,cfg['robustness']['seed']) for r in rows]
        summary[name]={}
        for variant in 'ABCDE':
            folder=output/'final'/variant
            clf=joblib.load(folder/'model.joblib');vectorizer=joblib.load(folder/'vectorizer.joblib')
            before=ex.sha256(folder/'vectorizer.joblib')
            probabilities=clf.predict_proba(vectorizer.transform(texts))
            labels=np.array([r['label'] for r in rows])
            summary[name][variant]=text_metrics(labels,probabilities)
            np.savez_compressed(destination/f'{name}_{variant}.npz',probabilities=probabilities,
                labels=labels,predictions=probabilities.argmax(axis=1),
                source_ids=np.array([r['source_id'] for r in rows]),group_ids=np.array([r['cv_group_id'] for r in rows]),
                text_sha256=np.array([hashlib.sha256(t.encode()).hexdigest() for t in texts]))
            require(ex.sha256(folder/'vectorizer.joblib')==before,'Оценка изменила TF-IDF')
    train.completed(output,manifest)  # Verify that evaluation left trained artifacts unchanged.
    write_json(destination/'metrics.json',summary)
    write_json(destination/'evaluation_receipt.json',{'all_training_completed_before_test':True,
        'model_training_performed':False,'seconds':time.perf_counter()-started,'seed':cfg['robustness']['seed']})
    manifest.update(status='completed_with_test',test_evaluated=True);write_json(output/'series.json',manifest)
    return analyse_run(output,repeats)


def analyse_run(output, repeats=2000):
    """Build the same analysis tables using only this run's histories and predictions."""
    from scripts.fastfood import train
    output=new_run_directory(output);manifest=train.checked_series(output);train.completed(output,manifest)
    require(read(output/'test/evaluation_receipt.json')['all_training_completed_before_test'],'Нет завершённой оценки')
    summary=read(output/'test/metrics.json');folder=output/'analysis';folder.mkdir(exist_ok=True)
    cv=[];validation=[];epochs=[];costs=[];classes=[]
    timings=read(output/'process_timings.json')['runs'] if (output/'process_timings.json').exists() else []
    wall={r['run']:r['subprocess_wall_seconds'] for r in timings}
    for job in manifest['jobs']:
        h=read(output/job['name']/'history.json');split='validation' if job['scope']=='final' else 'cv'
        row=dict(run=job['name'],variant=job['variant'],scope=job['scope'],split=split,**flatten_text_metrics(h['final_metrics']))
        (validation if split=='validation' else cv).append(row)
        for label,values in h['final_metrics']['per_class'].items():
            classes.append(dict(run=job['name'],variant=job['variant'],split=split,**{'class':int(label)},**values))
        for epoch in h['epochs']:
            entry={k:v for k,v in epoch.items() if k not in ['train_metrics','metrics']}
            entry.update(run=job['name'],variant=job['variant'],scope=job['scope'],split=split,
                **{'train_'+k:v for k,v in epoch['train_metrics'].items() if isinstance(v,(int,float))},
                **{'eval_'+k:v for k,v in epoch['metrics'].items() if isinstance(v,(int,float))})
            epochs.append(entry)
        last=h['epochs'][-1]
        costs.append(dict(run=job['name'],variant=job['variant'],scope=job['scope'],split=split,
            train_size=job['train_size'],evaluation_size=job['evaluation_size'],
            training_seconds=sum(e['training_seconds'] for e in h['epochs']),
            evaluation_seconds=sum(e['evaluation_seconds'] for e in h['epochs']),
            subprocess_wall_seconds=wall.get(job['name'],h['worker_work_seconds']),
            wall_scope='subprocess' if job['name'] in wall else 'worker',
            optimizer_updates=last['optimizer_updates'],processed_examples=last['processed_examples'],
            partial_fit_calls=last['batches'],peak_ram_mib=h['peak_ram_bytes']/2**20))
    clean=summary['clean'];robust=[]
    for variant,model in clean.items():
        for label,values in model['per_class'].items():
            classes.append(dict(variant=variant,split='test',**{'class':int(label)},**values))
    for condition,models in summary.items():
        for variant,m in models.items():
            robust.append(dict(variant=variant,condition=condition,**flatten_text_metrics(m),
                               **degradation(clean[variant]['f1_macro'],m['f1_macro'])))
    values=[predictions(v,output) for v in 'ABCDE'];first=values[0]
    for other in values[1:]:
        for key in ['source_ids','group_ids','labels']:np.testing.assert_array_equal(first[key],other[key])
    keys,draws,scores=bootstrap_f1(first['labels'],[v['probabilities'] for v in values],first['group_ids'],repeats=repeats,seed=manifest['configuration']['bootstrap']['seed'])
    intervals=paired_intervals(scores,{v:clean[v]['f1_macro'] for v in 'ABCDE'})
    intervals['includes_zero']=intervals.effect.eq('uncertain');intervals.to_csv(folder/'bootstrap_intervals.csv',index=False)
    pd.DataFrame(scores,columns=list('ABCDE')).to_csv(folder/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(folder/'bootstrap_samples.npz',groups=np.array(keys),draws=draws)
    for name,records in [('cv_runs',cv),('final_validation',validation),('epoch_metrics',epochs),('computational_costs',costs),('per_class',classes),('robustness',robust)]:
        save_table(folder/f'{name}.csv',records,columns=['run','variant','scope','split','f1_macro'] if not records else None)
    save_table(folder/'test_models.csv',[dict(variant=v,condition='clean',**flatten_text_metrics(clean[v])) for v in 'ABCDE'])
    write_json(folder/'analysis.json',{'dataset':'fastfood','source':str(output),'repeats':repeats,
        'purpose':manifest['configuration'].get('purpose','research_repeat'),'predictions':'new_run_only'})
    return folder
