"""Сравнение сохранённых результатов; по умолчанию — историческая серия HaGRID A–E.

Актуальные HaGRID A–F: results/hagrid/metadata/current_results.json.
Явные --fastfood/--hagrid выбирают другие локальные каталоги analysis.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.common import ROOT, read, result_table, require
from scripts.metrics import sample_sd, paired_intervals, degradation

DATASETS={'fastfood':('Fast Food','f1_macro','F1-macro'),
          'hagrid':('HaGRID','map50_95','mAP50–95')}


def incomplete_wall_time(rows):
    """An interrupted/resumed process without complete accounting is a lower bound."""
    if 'wall_is_lower_bound' in rows:
        return bool(rows.wall_is_lower_bound.fillna(False).eq(True).any())
    resumed = rows.get('resumed', pd.Series(False, index=rows.index)).eq(True)
    complete = rows.get('complete_process_seconds', pd.Series(np.nan, index=rows.index))
    return bool((resumed & complete.isna()).any())


def collect(sources=None):
    """Collect explicit analysis folders, or the historical published CSV comparison."""
    datasets=list(DATASETS) if sources is None else list(sources)
    require(set(datasets)<=set(DATASETS) and bool(datasets),'Неизвестный набор результатов')
    def table(dataset,name):
        if sources is None:return result_table(dataset,name)
        folder=Path(sources[dataset])
        require(read(folder/'analysis.json')['dataset']==dataset,'Анализ относится к другому датасету')
        return pd.read_csv(folder/(name+'.csv'))
    tables={name:[] for name in ['cv_summary','test_results','confidence_intervals','computational_costs','robustness']}
    for ds in datasets:
        _,metric,_=DATASETS[ds]
        cv=table(ds,'cv_runs');test=table(ds,'test_models').set_index('variant')
        costs=table(ds,'computational_costs')
        if ds=='fastfood':
            finals=costs[costs.scope.eq('final')].set_index('variant')
            train_key='training_seconds';wall_key='subprocess_wall_seconds'
        else:
            finals=costs[costs.fold.isna()].set_index('variant')
            train_key='train_seconds';wall_key='accounted_process_seconds'
        names = list(test.index)
        for variant in names:
            values=cv.loc[cv.variant.eq(variant),metric]
            tables['cv_summary'].append(dict(dataset=ds,variant=variant,metric=metric,
                mean=values.mean(),sample_sd=sample_sd(values) if len(values)>1 else np.nan,
                minimum=values.min(),maximum=values.max()))
            tables['test_results'].append(dict(dataset=ds,variant=variant,metric=metric,
                score=test.loc[variant,metric],gain_vs_A_pp=100*(test.loc[variant,metric]-(test.loc['A',metric] if 'A' in test.index else np.nan))))
            selected=costs[costs.variant.eq(variant)]
            tables['computational_costs'].append(dict(dataset=ds,variant=variant,
                series_train_seconds=selected[train_key].sum(),series_accounted_wall_seconds=selected[wall_key].sum(),
                final_train_seconds=finals.loc[variant,train_key],
                extra_final_train_seconds=finals.loc[variant,train_key]-(finals.loc['A',train_key] if 'A' in finals.index else np.nan),
                final_optimizer_updates=finals.loc[variant,'optimizer_updates'],
                series_optimizer_updates=selected.optimizer_updates.sum(),
                processed_examples=selected.processed_examples.sum(),wall_is_lower_bound=incomplete_wall_time(selected)))
        repeats=table(ds,'bootstrap_replicates')
        points=test[metric].to_dict()
        if ds=='hagrid':points=table(ds,'ap_reconstruction').set_index('variant').reconstructed_map50_95.to_dict()
        ci=paired_intervals(repeats[names],points)
        saved=table(ds,'bootstrap_intervals').set_index('comparison')
        for r in ci.to_dict('records'):
            a,b=r['comparison'].split('-')
            r.update(dataset=ds,archived_delta_pp=100*(test.loc[a,metric]-test.loc[b,metric]),bootstrap_delta_pp=r.pop('delta_pp'))
            for key in ['ci95_low_pp','ci95_high_pp']:
                np.testing.assert_allclose(r[key],saved.loc[r['comparison'],key],atol=1e-11)
            tables['confidence_intervals'].append(r)
        for r in table(ds,'robustness').to_dict('records'):
            clean=test.loc[r['variant'],metric]
            drop=degradation(clean,r[metric])
            expected=[np.nan if value is None else value for value in drop.values()]
            np.testing.assert_allclose([r['absolute_drop_pp'],r['relative_drop_percent']],expected,atol=1e-11)
            tables['robustness'].append(dict(dataset=ds,variant=r['variant'],condition=r['condition'],
                score=r[metric],retained_percent=100*r[metric]/clean if clean else np.nan,**drop))
    return {key:pd.DataFrame(rows) for key,rows in tables.items()}


def analyse(sources, output, figures=True):
    from scripts.common import new_run_directory, write_json
    output=new_run_directory(output);output.mkdir(parents=True,exist_ok=True)
    tables=collect(sources)
    for name,frame in tables.items():frame.to_csv(output/(name+'.csv'),index=False)
    write_json(output/'sources.json',{key:str(Path(value).resolve()) for key,value in sources.items()})
    if figures:
        from scripts.visualization import plot_comparison
        plot_comparison(tables=tables,output=output/'figures',historical=False)
    return tables


def validate_results():
    tables=collect()
    for ds,(_,metric,_) in DATASETS.items():
        count = 6 if ds == 'fastfood' else 5
        require(len(result_table(ds,'cv_runs'))==5*count,'Неполная CV')
        require(len(result_table(ds,'test_models'))==count,'Неполный Test')
        epochs=result_table(ds,'epoch_metrics')
        require(len(epochs)==(1800 if ds=='fastfood' else 1200),'Неполная история эпох')
        require(len(result_table(ds,'bootstrap_replicates'))==2000,'Неполный bootstrap')
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',action='store_true',help='Построить рисунки выбранной серии; без путей — исторической')
    parser.add_argument('--fastfood',type=Path,help='Каталог analysis выбранной серии Fast Food')
    parser.add_argument('--hagrid',type=Path,help='Каталог analysis выбранной серии HaGRID')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    sources={ds:getattr(args,ds) for ds in DATASETS if getattr(args,ds) is not None}
    if sources:
        require(args.output is not None,'Для новых результатов укажите отдельный --output')
        analyse(sources,args.output,args.figures)
        return
    tables=validate_results();folder=ROOT/'results/combined'
    (folder/'summary').mkdir(parents=True,exist_ok=True)
    (folder/'statistics').mkdir(exist_ok=True)
    tables['test_results'].to_csv(folder/'summary/test_gains.csv',index=False)
    tables['confidence_intervals'].to_csv(folder/'statistics/comparisons.csv',index=False)
    if args.figures:
        from scripts.visualization import plot_comparison
        plot_comparison()
    print('Историческое сравнение Fast Food A–F / HaGRID A–E: '
          '66 обучений, 3000 эпох и 19 интервалов; таблицы сохранены в results/combined/. '
          'Актуальные HaGRID A–F: results/hagrid/metadata/current_results.json; '
          'эти результаты командой по умолчанию не обрабатываются.')


if __name__=='__main__':main()
