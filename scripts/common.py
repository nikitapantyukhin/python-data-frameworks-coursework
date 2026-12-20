"""Чтение компактных результатов и неизменяемых локальных входов."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261213
CLASSES = ('like', 'dislike', 'palm', 'fist')
VARIANTS = {'A':'Original', 'B':'Manual', 'C':'Synthetic', 'D':'Combined', 'E':'Volume Control'}
TEXT_VARIANTS = dict(VARIANTS, F='Manual + Volume Control')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def write_jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')

def sha256(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()

def load_catalog(dataset):
    folder=ROOT/'data/processed/experiments'/dataset
    require((folder/'catalog.jsonl').exists(), 'Нужны локальные данные: см. docs/datasets.md')
    return read_jsonl(folder/'catalog.jsonl'), read(folder/'plan.json')


RESULT_TABLE_FOLDERS = {
    'ap_reconstruction': 'statistics',
    'bootstrap_intervals': 'statistics',
    'bootstrap_replicates': 'statistics',
    'comparable_updates': 'training',
    'computational_costs': 'training',
    'cv_runs': 'training',
    'epoch_metrics': 'training',
    'final_validation': 'training',
    'image_metadata': 'metadata',
    'manual_metadata': 'metadata',
    'original_metadata': 'metadata',
    'per_class': 'training',
    'pilot': 'pilot',
    'pilot_epochs': 'pilot',
    'robustness': 'robustness',
    'split_manifest': 'metadata',
    'test_models': 'training',
    'text_quality': 'synthetic_quality',
    'tsne': 'statistics',
}

def result_table(dataset, name):
    """Read the published CSV tables; HaGRID CSVs describe the historical A–E series."""
    import pandas as pd
    return pd.read_csv(ROOT/'results'/dataset/RESULT_TABLE_FOLDERS[name]/(name+'.csv'))


def new_run_directory(path):
    """Keep repeat experiments away from the frozen research artifacts."""
    path=Path(path).resolve()
    protected=[ROOT/'results', ROOT/'data', ROOT/'.local/fastfood_main',
               ROOT/'.local/hagrid_main_import', ROOT/'.local/transfer',
               ROOT/'.local/fastfood_synthetic_quality', ROOT/'.local/hagrid_synthetic_quality',
               ROOT/'.local/fastfood_training_pilot', ROOT/'.local/hagrid_cpu_pilot',
               ROOT/'.local/repository_refactor']
    require(not any(path.is_relative_to(p.resolve()) for p in protected),
            'Для нового эксперимента нужен отдельный каталог, например .local/repeats/')
    return path


def run_data(folder):
    folder=Path(folder)
    return read_jsonl(folder/'catalog.jsonl'), read(folder/'plan.json')


def data_identity(folder):
    return {name:sha256(Path(folder)/name) for name in ['catalog.jsonl','plan.json']}


def save_table(path, rows, columns=None):
    import pandas as pd
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=columns).to_csv(path,index=False)
