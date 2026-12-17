"""Явный запуск фиксированной серии Fast Food в отдельный новый каталог."""
from __future__ import annotations

from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, time
import joblib
import numpy as np
from scripts import experiments as ex, training
from scripts.common import read, new_run_directory, run_data, data_identity
ROOT=ex.ROOT
OUTPUT=ROOT/'.local/repeats/fastfood'
CONFIG=ROOT/'configs/fastfood_training.json'
MODULE='scripts.fastfood.train'
def scopes(plan):
    return [(f"fold_{s['fold']}", s) for s in plan['cv']] + [('final', plan['final'])]


def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def prepare(config=CONFIG, output=OUTPUT, data=None, base_series=None):
    started = time.perf_counter()
    cfg = dict(config) if isinstance(config,dict) else read(config)
    ex.require(cfg['status'] == 'frozen_after_fastfood_pilot', 'configuration is not frozen')
    ex.require(cfg['variants'] and set(cfg['variants']) <= set('ABCDEF') and
               len(cfg['variants']) == len(set(cfg['variants'])), 'invalid selected variants')
    output = new_run_directory(output)
    ex.require(not (output / 'series.json').exists(), 'series already prepared; use its frozen manifest')
    data=Path(data or ROOT/'data/processed/experiments/fastfood').resolve()
    catalog, plan = run_data(data)
    if 'F' in cfg['variants'] and 'F' not in plan['final']['variants']:
        # A normal new A–F series can consume the frozen legacy five-way plan.
        from scripts.common import write_jsonl
        for _, scope in scopes(plan):
            ex.audit_scope(catalog, scope, 'fastfood')
            ex.extend_fastfood_scope(catalog, scope)
        plan.update(variants=dict(ex.VARIANTS, F='Manual + Volume Control'), cv_runs=30, final_runs=6)
        data = output/'data'
        write_jsonl(data/'catalog.jsonl', catalog)
        ex.write_json(data/'plan.json', plan)
    for _,scope in scopes(plan):ex.audit_scope(catalog,scope,'fastfood')
    by_id = {r['source_id']: r for r in catalog}
    jobs = []
    representations = {}
    for name, scope in scopes(plan):
        fit_start = time.perf_counter()
        fit_ids = scope['variants']['A']
        path = output / 'representations' / f'{name}.joblib'
        path.parent.mkdir(parents=True, exist_ok=True)
        if base_series is None:
            vectorizer = training.fit_representation([by_id[i]['text'] for i in fit_ids], cfg['fastfood']['tfidf'])
            joblib.dump(vectorizer, path)
        else:
            base = read(Path(base_series) / 'series.json')
            for key in ['fastfood', 'epochs', 'checkpoint', 'early_stopping', 'seed', 'folds', 'robustness', 'bootstrap']:
                ex.require(cfg[key] == base['configuration'][key], 'approved protocol differs: ' + key)
            reference = base['representations'][name]
            source = Path(base_series) / reference['path']
            ex.require(reference['fit_ids'] == fit_ids and ex.sha256(source) == reference['sha256'],
                       'saved Original representation differs')
            shutil.copyfile(source, path)
            vectorizer = joblib.load(path)
        representations[name] = {'path': str(path.relative_to(output)), 'sha256': ex.sha256(path),
                                 'fit_ids': fit_ids, 'n_features': len(vectorizer.vocabulary_),
                                 'fit_save_seconds': time.perf_counter() - fit_start,
                                 'initial_state_sha256': training.text_state_hash(training.fresh_text_model(
                                     len(vectorizer.vocabulary_), scope['seed'], cfg['fastfood']['sgd']))}
        jobs.extend({'name': f'{name}/{variant}', 'scope': name, 'variant': variant,
                     'seed': scope['seed'], 'train_size': len(scope['variants'][variant]),
                     'evaluation_size': len(scope['validation'] if name == 'final' else scope['evaluation'])}
                    for variant in cfg['variants'])
    manifest = {'status': 'prepared_not_trained', 'configuration': cfg,
                'configuration_sha256': fingerprint(cfg), 'data_dir':str(data),
                'data_audit':data_identity(data), 'dataset':'fastfood',
                'representations': representations, 'jobs': jobs,
                'prepare_seconds': time.perf_counter() - started, 'test_evaluated': False}
    ex.write_json(output / 'series.json', manifest)
    return manifest


def checked_series(output):
    output = Path(output)
    manifest = read(output / 'series.json')
    ex.require(fingerprint(manifest['configuration']) == manifest['configuration_sha256'], 'configuration modified')
    new_run_directory(output)
    current = data_identity(manifest['data_dir'])
    ex.require(current == manifest['data_audit'], 'data/plan changed since preparation')
    return manifest


def series_data(output):
    manifest=checked_series(output)
    return run_data(manifest['data_dir'])


def run_one(job_name, output=OUTPUT):
    started = time.perf_counter()
    output = Path(output)
    manifest = checked_series(output)
    job = next(j for j in manifest['jobs'] if j['name'] == job_name)
    catalog, plan = series_data(output)
    scope = dict(scopes(plan))[job['scope']]
    ex.audit_scope(catalog, scope, 'fastfood')
    by_id = {r['source_id']: r for r in catalog}
    representation = manifest['representations'][job['scope']]
    ex.require(representation['fit_ids'] == scope['variants']['A'], 'TF-IDF fit IDs are not Original Train')
    path = output / representation['path']
    ex.require(ex.sha256(path) == representation['sha256'], 'shared vectorizer modified')
    vectorizer = joblib.load(path)
    expected = representation['initial_state_sha256']
    ex.require(training.text_state_hash(training.fresh_text_model(len(vectorizer.vocabulary_),
               job['seed'], manifest['configuration']['fastfood']['sgd'])) == expected, 'initialization differs')
    train_rows = [by_id[i] for i in scope['variants'][job['variant']]]
    evaluation_ids = scope['validation'] if job['scope'] == 'final' else scope['evaluation']
    evaluation_rows = [by_id[i] for i in evaluation_ids]
    training.train_text_epochs(vectorizer, train_rows, evaluation_rows, output / job['name'],
                               job['seed'], manifest['configuration'])
    result = read(output / job['name'] / 'history.json')
    ex.require(result['initial_state_sha256'] == expected, 'actual initialization differs')
    result.update(tfidf_provenance=representation, job=job,
                  worker_work_seconds=time.perf_counter() - started,
                  series_configuration_sha256=manifest['configuration_sha256'])
    ex.write_json(output / job['name'] / 'history.json', result)


def completed(output, manifest):
    for job in manifest['jobs']:
        path = Path(output) / job['name'] / 'history.json'
        ex.require(path.is_file(), f"run missing: {job['name']}")
        result = read(path)
        ex.require(result['status'] == 'completed' and len(result['epochs']) == manifest['configuration']['epochs']
                   and result.get('series_configuration_sha256') == manifest['configuration_sha256'],
                   f"run incomplete or configuration differs: {job['name']}")
        for name,digest in result['artifact_sha256'].items():
            ex.require(ex.sha256(path.parent/name)==digest,'trained artifact changed: '+str(path.parent/name))


def run_series(output=OUTPUT):
    started = time.perf_counter()
    output = Path(output)
    manifest = checked_series(output)
    timing_path = output / 'process_timings.json'
    timings = read(timing_path) if timing_path.exists() else {'runs': []}
    for job in manifest['jobs']:
        path = output / job['name'] / 'history.json'
        if path.exists():
            state = read(path)
            ex.require(state['status'] == 'completed' and state.get('series_configuration_sha256') ==
                       manifest['configuration_sha256'], 'failed/partial run needs a fresh output directory')
            continue
        run_started = time.perf_counter()
        subprocess.run([sys.executable, '-m', MODULE, 'run-one', '--job', job['name'],
                        '--output', str(output)], cwd=ROOT, check=True,
                       env={**os.environ, **{k: str(v) for k, v in
                            manifest['configuration']['fastfood']['cpu_threads'].items()}})
        timings['runs'].append({'run': job['name'], 'subprocess_wall_seconds': time.perf_counter() - run_started})
        ex.write_json(timing_path, timings)
        print(f"Completed {job['name']}: {timings['runs'][-1]['subprocess_wall_seconds']:.3f} s", flush=True)
    completed(output, manifest)
    manifest['status'] = 'all_models_trained_test_not_evaluated'
    timings['invocation_wall_seconds'] = time.perf_counter() - started
    ex.write_json(timing_path, timings)
    ex.write_json(output / 'series.json', manifest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','run-one'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--job')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--base-series',type=Path)
    args=parser.parse_args()
    ex.require(args.output.resolve()!=(ROOT/'.local/fastfood_main').resolve(),'Исходная серия защищена; выберите новый каталог')
    if args.action=='prepare':prepare(config=args.config,output=args.output,data=args.data,base_series=args.base_series)
    elif args.action=='run':run_series(args.output)
    else:run_one(args.job,args.output)

if __name__=='__main__':main()
