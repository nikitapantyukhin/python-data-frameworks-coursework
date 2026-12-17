"""Оценка новых моделей и отдельный анализ сохранённых текстовых предсказаний."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
import joblib
import pandas as pd
import numpy as np
from scripts.common import ROOT, SEED, TEXT_VARIANTS, require, read, write_json, save_table, new_run_directory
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
    return {v:text_metrics(predictions(v)['labels'],predictions(v)['probabilities']) for v in TEXT_VARIANTS}

def bootstrap(repeats=2000, source=None):
    names = list(TEXT_VARIANTS) if source is None else read(Path(source)/'series.json')['configuration']['variants']
    values=[predictions(v,source) for v in names];first=values[0]
    for other in values[1:]:
        for key in ['source_ids','group_ids','labels']:np.testing.assert_array_equal(first[key],other[key])
    _,_,scores=bootstrap_f1(first['labels'],[v['probabilities'] for v in values],first['group_ids'],repeats=repeats)
    points={v:text_metrics(values[i]['labels'],values[i]['probabilities'])['f1_macro'] for i,v in enumerate(names)}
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
        for variant in cfg['variants']:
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
            classes.append(dict(run=job['name'],variant=job['variant'],scope=job['scope'],split=split,**{'class':int(label)},**values))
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
    for condition,models in summary.items():
        for variant,m in models.items():
            robust.append(dict(variant=variant,condition=condition,**flatten_text_metrics(m),
                               **degradation(clean[variant]['f1_macro'],m['f1_macro'])))
    names=manifest['configuration']['variants']
    values=[predictions(v,output) for v in names];first=values[0]
    for other in values[1:]:
        for key in ['source_ids','group_ids','labels']:np.testing.assert_array_equal(first[key],other[key])
    keys,draws,scores=bootstrap_f1(first['labels'],[v['probabilities'] for v in values],first['group_ids'],repeats=repeats,seed=manifest['configuration']['bootstrap']['seed'])
    intervals=paired_intervals(scores,{v:clean[v]['f1_macro'] for v in names})
    intervals['includes_zero']=intervals.effect.eq('uncertain');intervals.to_csv(folder/'bootstrap_intervals.csv',index=False)
    pd.DataFrame(scores,columns=names).to_csv(folder/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(folder/'bootstrap_samples.npz',groups=np.array(keys),draws=draws)
    for name,records in [('cv_runs',cv),('final_validation',validation),('epoch_metrics',epochs),('computational_costs',costs),('per_class',classes),('robustness',robust)]:
        save_table(folder/f'{name}.csv',records,columns=['run','variant','scope','split','f1_macro'] if not records else None)
    save_table(folder/'test_models.csv',[dict(variant=v,condition='clean',**flatten_text_metrics(clean[v])) for v in names])
    write_json(folder/'analysis.json',{'dataset':'fastfood','source':str(output),'repeats':repeats,
        'purpose':manifest['configuration'].get('purpose','research_repeat'),'predictions':'new_run_only'})
    return folder


def publish_extension(output, base=ROOT/'.local/fastfood_main'):
    """Append real F results; preserve primary A–E files in their frozen series.

    Research tables are additive. Existing group draws and bootstrap columns are
    reused verbatim as numbers. No A–E model is trained or evaluated again.
    """
    import shutil
    from scipy.stats import t
    from scripts.fastfood import train
    from scripts.common import run_data, sha256
    output=Path(output).resolve();base=Path(base)
    manifest=train.checked_series(output);train.completed(output,manifest)
    require(manifest['configuration']['variants']==['F'], 'Expected F-only extension')
    root=ROOT/'results/fastfood';analysis=output/'analysis'
    catalog,plan=run_data(manifest['data_dir']);by_id={r['source_id']:r for r in catalog}
    read_csv=lambda p:pd.read_csv(p,float_precision='round_trip')
    summary=read(output/'test/metrics.json')
    # Verify exactly paired IDs, labels, groups and actual distorted text hashes.
    for condition in summary:
        with np.load(base/'test'/f'{condition}_A.npz') as old, np.load(output/'test'/f'{condition}_F.npz') as new:
            for key in ['source_ids','group_ids','labels','text_sha256']:
                np.testing.assert_array_equal(old[key],new[key])
    additions={}
    for name in ['cv_runs','final_validation','epoch_metrics','per_class','test_models','robustness']:
        additions[name]=read_csv(analysis/(name+'.csv'))
    # Legacy F analysis is read in memory; primary run files stay untouched.
    per_class=additions['per_class']
    per_class=per_class[per_class.split.isin(['cv','validation'])].copy()
    per_class['scope']=per_class.run.map({j['name']:j['scope'] for j in manifest['jobs']})
    require(per_class.scope.notna().all(), 'Unknown per-class evaluation scope')
    additions['per_class']=per_class
    costs=[];comparable=[];train_metrics=[];members=[]
    wall={r['run']:r['subprocess_wall_seconds'] for r in read(output/'process_timings.json')['runs']}
    for scope_name,scope in train.scopes(plan):
        ex.audit_scope(catalog,scope,'fastfood')
        for variant,ids in scope['variants'].items():
            folder=output if variant=='F' else base
            h=read(folder/scope_name/variant/'history.json')
            require(h['train_ids']==ids, 'Saved training membership differs')
            train_metrics.append(dict(run=f'{scope_name}/{variant}',scope=scope_name,variant=variant,
                split='train',**flatten_text_metrics(h['epochs'][-1]['train_metrics'])))
            if variant!='F':continue
            require(h['configuration']['fastfood']==read(base/'series.json')['configuration']['fastfood'], 'Hyperparameters differ')
            rows=[by_id[i] for i in ids]
            train_path=folder/scope_name/variant/'predictions/train_final.npz'
            if not train_path.exists():
                vectorizer=joblib.load(folder/scope_name/variant/'vectorizer.joblib')
                model=joblib.load(folder/scope_name/variant/'model.joblib')
                probs=model.predict_proba(vectorizer.transform([r['text'] for r in rows]))
                np.savez_compressed(train_path,probabilities=probs,predictions=probs.argmax(axis=1),
                    labels=np.array([r['label'] for r in rows]),source_ids=np.array(ids),
                    group_ids=np.array([r['cv_group_id'] for r in rows]))
            with np.load(train_path) as saved_train:
                np.testing.assert_array_equal(saved_train['source_ids'],ids)
                actual=flatten_text_metrics(text_metrics(saved_train['labels'],saved_train['probabilities']))
            expected=flatten_text_metrics(h['epochs'][-1]['train_metrics'])
            np.testing.assert_allclose(list(actual.values()),list(expected.values()),atol=1e-13,rtol=0)
            for r in rows:
                members.append(dict(scope=scope_name,variant=variant,**{k:r.get(k,'') for k in
                    ['source_id','parent_source_id','group_id','cv_group_id','label','source','method']},
                    text_sha256=hashlib.sha256(r['text'].encode()).hexdigest()))
            costs.append(dict(run=f'{scope_name}/F',variant='F',scope=scope_name,
                split='validation' if scope_name=='final' else 'cv',train_size=len(ids),evaluation_size=len(h['evaluation_ids']),
                tfidf_fit_seconds_in_run=0,transform_seconds=h['transform_seconds'],
                training_seconds=sum(e['training_seconds'] for e in h['epochs']),
                evaluation_seconds=sum(e['evaluation_seconds'] for e in h['epochs']),
                epoch_saving_seconds=sum(e['saving_seconds'] for e in h['epochs']),
                initial_saving_seconds=h['initial_save_seconds'],final_saving_verification_seconds=h['final_save_verify_seconds'],
                trainer_seconds=h['total_seconds'],worker_work_seconds=h['worker_work_seconds'],
                subprocess_wall_seconds=wall[f'{scope_name}/F'],peak_ram_mib=h['peak_ram_bytes']/2**20,
                processed_examples=h['epochs'][-1]['processed_examples'],partial_fit_calls=h['epochs'][-1]['batches'],
                optimizer_updates=h['epochs'][-1]['optimizer_updates']))
            for budget in [len(scope['variants']['A'])*n for n in [12.5,25,50]]:
                e=max((e for e in h['epochs'] if e['optimizer_updates']<=budget),key=lambda e:e['epoch'])
                comparable.append(dict(run=f'{scope_name}/F',variant='F',scope=scope_name,
                    split='validation' if scope_name=='final' else 'cv',budget_updates=int(budget),
                    actual_updates=e['optimizer_updates'],epoch=e['epoch'],f1_macro=e['metrics']['f1_macro'],log_loss=e['metrics']['log_loss']))
    additions['computational_costs']=pd.DataFrame(costs)
    additions['comparable_updates']=pd.DataFrame(comparable)
    for name,new in additions.items():
        sub='robustness' if name=='robustness' else 'training';path=root/sub/(name+'.csv')
        old=read_csv(path)
        if 'F' in set(old.variant):
            # Idempotent publication checks membership and measurements.
            saved=old[old.variant.eq('F')].reset_index(drop=True)
            pd.testing.assert_frame_equal(saved,new.reindex(columns=old.columns).reset_index(drop=True),check_dtype=False,atol=1e-12,rtol=0)
        else:new.reindex(columns=old.columns).to_csv(path,mode='a',header=False,index=False)
    shutil.copyfile(output/'test/clean_F.npz',root/'predictions/test_F.npz')
    # Existing bootstrap draws are authoritative. Recomputed F must match them.
    saved=np.load(root/'statistics/bootstrap_samples.npz')
    fresh=np.load(analysis/'bootstrap_samples.npz')
    np.testing.assert_array_equal(saved['group_keys'],fresh['groups'])
    np.testing.assert_array_equal(saved['group_draws'],fresh['draws'])
    replicates=read_csv(root/'statistics/bootstrap_replicates.csv')
    replicates['F']=read_csv(analysis/'bootstrap_replicates.csv')['F']
    # Preserve the exact textual A–E columns as well as their floating values.
    path=root/'statistics/bootstrap_replicates.csv'
    lines=path.read_text().splitlines()
    columns=lines[0].split(',');keep=[i for i,name in enumerate(columns) if name!='F']
    path.write_text(','.join(columns[i] for i in keep)+',F\n'+''.join(','.join(line.split(',')[i] for i in keep)+','+repr(float(value))+'\n'
        for line,value in zip(lines[1:],replicates['F'])))
    test=read_csv(root/'training/test_models.csv').set_index('variant')
    ci=paired_intervals(replicates[list('ABCDEF')],test.f1_macro.to_dict())
    ci['includes_zero']=ci.effect.eq('uncertain')
    path=root/'statistics/bootstrap_intervals.csv';old=read_csv(path)
    for r in ci[ci.comparison.isin(old.comparison)].to_dict('records'):
        row=old.set_index('comparison').loc[r['comparison']]
        np.testing.assert_allclose([r[k] for k in ['delta_pp','ci95_low_pp','ci95_high_pp']],row[['delta_pp','ci95_low_pp','ci95_high_pp']].astype(float),atol=1e-12,rtol=0)
    ci[~ci.comparison.isin(old.comparison)].reindex(columns=old.columns).to_csv(path,mode='a',header=False,index=False)
    # Keep original bootstrap_samples.npz (five columns) as primary evidence.
    np.savez_compressed(root/'statistics/bootstrap_samples_AF.npz',group_keys=saved['group_keys'],
        group_draws=saved['group_draws'],f1_macro=replicates[list('ABCDEF')].to_numpy(),variants=np.array(list('ABCDEF')))
    cv=read_csv(root/'training/cv_runs.csv');stats=[]
    keys=['accuracy','precision','recall','f1','f1_macro','log_loss','precision_0','recall_0','f1_0','precision_1','recall_1','f1_1']
    for variant,part in cv.groupby('variant',sort=False):
        for key in keys:
            values=part[key];n=len(values);sd=values.std(ddof=1);margin=t.ppf(.975,n-1)*sd/np.sqrt(n)
            stats.append(dict(variant=variant,metric=key,n=n,mean=values.mean(),sample_sd=sd,
                ci95_low=values.mean()-margin,ci95_high=values.mean()+margin,
                interval='descriptive_t_over_folds_not_independent_replications'))
    save_table(root/'statistics/cv_summary.csv',stats)
    save_table(root/'training/train_metrics.csv',train_metrics)
    save_table(root/'metadata/F_membership.csv',members)
    design=read(root/'metadata/design.json');design['final']['train']['F']=len(plan['final']['variants']['F'])
    for row,scope in zip(design['folds'],plan['cv']):row['F']=len(scope['variants']['F'])
    write_json(root/'metadata/design.json',design)
    write_json(root/'metadata/extension_F.json',dict(series=str(output.relative_to(ROOT)),
        configuration=manifest['configuration'],jobs=manifest['jobs'],representations=manifest['representations'],
        source_data_audit=manifest['data_audit'],status=manifest['status'],
        process_timings=read(output/'process_timings.json'),
        checks={'paired_corrupted_text_sha256':True,'exact_B_manual_E_synthetic':True,
                'saved_F_train_metrics_verified':True,'hyperparameters_unchanged':True},
        runs=[dict(run=j['name'],history_sha256=sha256(output/j['name']/'history.json'),
            artifacts=read(output/j['name']/'history.json')['artifact_sha256']) for j in manifest['jobs']]))
    return ci


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['evaluate','publish-extension'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='evaluate':evaluate_finals(args.output)
    else:publish_extension(args.output)
