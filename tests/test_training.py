"""Проверки корректности исследовательских данных и вычислений."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
import contextlib, io, json, math, tempfile, unittest, importlib.util
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, log_loss
from scripts import training
from scripts.common import ROOT, read
def rows():
    return [dict(source_id=str(i), cv_group_id=f'g{i}', split='train', source='original',
                 text=text, label=i % 2) for i, text in enumerate([
                     'плохой холодный обед', 'хороший вкусный обед',
                     'плохой медленный сервис', 'хороший быстрый сервис'])]

def config():
    cfg = deepcopy(training.protocol())
    cfg['epochs'] = 3
    cfg['fastfood']['batch_size'] = 3
    return cfg

class RepresentationTests(unittest.TestCase):
    def test_vocabulary_and_idf_match_original_only_fit(self):
        train = ['исходный хороший обед', 'исходный плохой сервис']
        v = training.fit_representation(train)
        expected = TfidfVectorizer(**dict(training.protocol()['fastfood']['tfidf'], ngram_range=(1, 2))).fit(train)
        before = v.idf_.copy()
        for extra in ['синтетический неведомый', 'ручной вкуснейший', 'оценочный чужой']:
            v.transform([extra] * 100)
        self.assertEqual(v.vocabulary_, expected.vocabulary_)
        np.testing.assert_array_equal(v.idf_, before)
        np.testing.assert_array_equal(v.idf_, expected.idf_)
        self.assertNotIn('оценочный', v.vocabulary_)

    def test_idf_has_original_document_count(self):
        v = training.fit_representation(['общий редкий', 'общий частый', 'общий частый'])
        self.assertAlmostEqual(v.idf_[v.vocabulary_['редкий']], np.log(4 / 2) + 1)
        self.assertEqual(v.idf_[v.vocabulary_['общий']], 1)

    def test_preprocessing_keeps_negation_and_default_linear_tf(self):
        v = training.fit_representation(['НЕ вкусно', 'очень вкусно'])
        self.assertIn('не', v.vocabulary_)
        self.assertIn('не вкусно', v.vocabulary_)
        self.assertFalse(v.sublinear_tf)
        self.assertEqual(v.max_df, 1.0)
        self.assertIsNone(v.stop_words)

class EpochTests(unittest.TestCase):
    def train(self, destination):
        r = rows()
        v = training.fit_representation([x['text'] for x in r])
        evaluation = [dict(x, source_id='eval' + x['source_id'], cv_group_id='eval' + x['cv_group_id'],
                           split='validation') for x in r[:2]]
        model = training.train_text_epochs(v, r, evaluation, destination, seed=42, config=config())
        return model, v, r, evaluation, read(Path(destination) / 'history.json')

    def test_native_sgd_updates_equal_logged_model(self):
        with tempfile.TemporaryDirectory() as d:
            model, v, r, _, state = self.train(d)
            native = SGDClassifier(random_state=42, **config()['fastfood']['sgd'])
            rng = np.random.default_rng(42)
            x = v.transform([i['text'] for i in r])
            y = np.array([i['label'] for i in r])
            for _ in range(3):
                order = rng.permutation(4)
                for start in range(0, 4, 3):
                    idx = order[start:start + 3]
                    native.partial_fit(x[idx], y[idx], classes=[0, 1])
            np.testing.assert_array_equal(model.coef_, native.coef_)
            np.testing.assert_array_equal(model.intercept_, native.intercept_)
            self.assertEqual(model.t_, 13)
            self.assertEqual(state['epochs'][-1]['optimizer_updates'], 12)
            self.assertEqual(state['epochs'][-1]['batches'], 6)

    def test_fresh_runs_are_exactly_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            a, _, _, _, sa = self.train(Path(d) / 'a')
            b, _, _, _, sb = self.train(Path(d) / 'b')
            self.assertEqual(training.text_state_hash(a), training.text_state_hash(b))
            self.assertEqual(sa['initial_state_sha256'], sb['initial_state_sha256'])
            self.assertNotEqual(sa['initial_state_sha256'], sa['final_state_sha256'])

    def test_artifacts_align_and_reload_with_exact_probabilities(self):
        with tempfile.TemporaryDirectory() as d:
            model, v, r, evaluation, state = self.train(d)
            self.assertEqual(state['status'], 'completed')
            self.assertTrue(state['save_load_verified'])
            self.assertFalse(state['test_used'])
            self.assertEqual(len(state['epochs']), 3)
            with np.load(Path(d) / 'predictions/epoch_003.npz', allow_pickle=False) as p:
                np.testing.assert_array_equal(p['probabilities'], model.predict_proba(v.transform([x['text'] for x in evaluation])))
                self.assertEqual(p['source_ids'].tolist(), state['evaluation_ids'])
                self.assertEqual(p['group_ids'].tolist(), state['evaluation_group_ids'])
                self.assertEqual(p['labels'].tolist(), state['evaluation_labels'])
            initial = joblib.load(Path(d) / 'initial_model.joblib')
            self.assertFalse(initial.coef_.any())
            self.assertEqual(initial.t_, 1)
            for epoch in state['epochs']:
                for key in ['training_seconds', 'evaluation_seconds', 'saving_seconds', 'peak_ram_bytes']:
                    self.assertGreater(epoch[key], 0)
                self.assertIn('log_loss', epoch['train_metrics'])

    def test_test_rows_are_rejected_before_transform(self):
        for split_in_train in (False, True):
            with self.subTest(split_in_train=split_in_train), tempfile.TemporaryDirectory() as d:
                r = rows()
                ev = [dict(r[0], split='test')]
                if split_in_train:
                    r[0]['split'] = 'test'
                    ev = [dict(r[1], split='validation')]
                with patch.object(training, 'fresh_text_model') as factory:
                    with self.assertRaisesRegex(ValueError, 'Test forbidden'):
                        training.train_text_epochs(None, r, ev, d, config=config())
                    factory.assert_not_called()

    def test_existing_run_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            self.train(d)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                self.train(d)

    def test_nonfinite_training_marks_failed_status(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(training, 'text_metrics', side_effect=ValueError('nonfinite')):
                with self.assertRaisesRegex(ValueError, 'nonfinite'):
                    self.train(d)
            state = read(Path(d) / 'history.json')
            self.assertEqual(state['status'], 'failed')
            self.assertIn('nonfinite', state['error'])

class ScratchModelTests(unittest.TestCase):
    def test_zero_initialization_and_native_first_step(self):
        a=training.fresh_text_model(4,42);b=training.fresh_text_model(4,42)
        self.assertEqual(training.text_state_hash(a),training.text_state_hash(b))
        self.assertFalse(a.coef_.any());self.assertFalse(a.intercept_.any());self.assertEqual(a.t_,1)

    def test_yolo_initialization_and_frozen_conditions(self):
        try:import torch,ultralytics
        except ImportError:self.skipTest('Optional requirements-training.txt not installed')
        from scripts.hagrid.train import configuration
        cfg=configuration();self.assertEqual(cfg['epochs'],40)
        kw=training.yolo_train_kwargs('not_used.yaml',config=cfg)
        self.assertFalse(kw['pretrained']);self.assertFalse(kw['amp']);self.assertEqual(kw['batch'],16)
        self.assertEqual(kw['imgsz'],320);self.assertEqual(kw['lr0'],.01);self.assertEqual(kw['lrf'],1)
        a=training.fresh_yolo();b=training.fresh_yolo()
        self.assertEqual(training.torch_state_hash(a.model),training.torch_state_hash(b.model))
        self.assertEqual(a.model.yaml['nc'],4);self.assertFalse(a.ckpt)

    def test_last_epoch_adapter_does_not_select_validation_best(self):
        try:from ultralytics.models.yolo.detect import DetectionTrainer
        except ImportError:self.skipTest('Optional training tools not installed')
        cls=training.fixed_epoch_trainer();instance=object.__new__(cls);instance.epoch=4
        with patch.object(DetectionTrainer,'validate',return_value=({'quality':.1},.9)):
            self.assertEqual(instance.validate(),({'quality':.1},5.0))
        self.assertIsNone(instance.final_eval())


# All inputs below are generated technical fixtures, never the research Test.
def technical_data(ds,folder,cv=False):
 from scripts import experiments as ex
 from scripts.common import write_json,write_jsonl
 import copy
 folder.mkdir(parents=True,exist_ok=True);original=[];manual=[]
 counts=[('train',16 if ds=='fastfood' else 8),('validation',4),('test',8)]
 for split,n in counts:
  for i in range(n):
   cls=i%(2 if ds=='fastfood' else 4);sid=f'smoke_{ds}_{split}_{i}'
   row={'source_id':sid,'source':'original','split':split,'group_id':sid,'method':'none','label':cls}
   if ds=='fastfood':row['text']=('плохой холодный обед' if cls==0 else 'хороший вкусный обед')+f' номер {i} {split}'
   else:
    row.update(label=ex.CLASSES[cls],primary_class=ex.CLASSES[cls],labels=[ex.CLASSES[cls]],bboxes=[[.2,.2,.4,.4]],
      width=96,height=96,user_id=f'testgroup{i//4}' if split=='test' else sid)
    image=Image.new('RGB',(96,96),(100,110,120));ImageDraw.Draw(image).rectangle((20,20,57,57),fill=(50+cls*40,30,200))
    image.putpixel((0,0),(len(original),1,2));path=folder/(sid+'.png');image.save(path)
    row.update(path=str(path),sha256=ex.sha256(path),yolo_boxes=[[cls,.4,.4,.4,.4]])
   original.append(row)
 for i in range(4):
  row=copy.deepcopy(original[i]);row.update(source_id=f'smoke_{ds}_manual_{i}',group_id=f'manual_{i}',source='manual',split='train')
  if ds=='fastfood':row['text']+=' дополнительный отзыв'
  else:
   # Independent technical input, not a copied training image with a false new identity.
   image=Image.new('RGB',(96,96),(80,90,100));ImageDraw.Draw(image).rectangle((20,20,57,57),fill=(i*35,180,40));image.putpixel((0,0),(i,3,7))
   path=folder/(row['source_id']+'.png');image.save(path);row.update(path=str(path),sha256=ex.sha256(path),user_id=row['source_id'])
  manual.append(row)
 ex.assign_groups(original,manual,ds);synthetic=[];methods=('synonym_replacement','llm_paraphrasing') if ds=='fastfood' else ('geometric','photometric')
 for parent in [r for r in original if r['split']=='train']:
  for method in methods:
   row=copy.deepcopy(parent);row.update(source_id=parent['source_id']+'_'+method,parent_source_id=parent['source_id'],source='synthetic',method=method)
   if ds=='fastfood':row['text']+=' '+method
   synthetic.append(row)
 catalog=original+manual+synthetic;train=[r for r in original if r['split']=='train'];val=[r for r in original if r['split']=='validation'];test=[r for r in original if r['split']=='test']
 classes=(0,1) if ds=='fastfood' else ex.CLASSES;final=ex.make_scope(catalog,train,test,val,classes,methods,ex.SEED,ds);final['validation']=[r['source_id'] for r in val];folds=[]
 if cv:
  for i in range(2):
   evaluation=train[i*8:(i+1)*8];training=[r for r in train if r not in evaluation]
   scope=ex.make_scope(catalog,training,evaluation,val+test,classes,methods,ex.SEED+i+1,ds);scope['fold']=i+1;folds.append(scope)
 plan={'final':final,'cv':folds,'seed':ex.SEED};write_jsonl(folder/'catalog.jsonl',catalog);write_json(folder/'plan.json',plan)
 return folder


class NewTextSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.fastfood import train, evaluate
        cls.temporary=tempfile.TemporaryDirectory();cls.base=Path(cls.temporary.name)
        cls.output=cls.base/'models';data=technical_data('fastfood',cls.base/'data',cv=True)
        cfg=read(ROOT/'configs/fastfood_training.json');cfg.update(epochs=1,purpose='technical_test')
        manifest=train.prepare(config=cfg,output=cls.output,data=data)
        with patch.object(evaluate.joblib,'load',side_effect=AssertionError('Test loaded before completion')):
            with unittest.TestCase().assertRaisesRegex(ValueError,'run missing'):
                evaluate.evaluate_finals(cls.output,repeats=12)
        for job in manifest['jobs']:train.run_one(job['name'],cls.output)
        # Evaluation must use transform only, including after loading each saved vectorizer.
        with patch.object(TfidfVectorizer,'fit',side_effect=AssertionError('Test fit')),             patch.object(TfidfVectorizer,'fit_transform',side_effect=AssertionError('Test fit_transform')):
            cls.analysis=evaluate.evaluate_finals(cls.output,repeats=12)

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def test_new_predictions_statistics_and_tables_share_the_new_source(self):
        from scripts.fastfood import evaluate
        from scripts.compare import analyse
        tables=analyse({'fastfood':self.analysis},self.base/'comparison',figures=False)
        self.assertEqual(len(tables['confidence_intervals']),12)
        self.assertEqual(len(tables['robustness']),30)
        self.assertEqual(set(tables['test_results'].dataset),{'fastfood'})
        for v in 'ABCDEF':
            pred=evaluate.predictions(v,self.output)
            self.assertTrue(all(x.startswith('smoke_fastfood_test_') for x in pred['source_ids']))
            model=joblib.load(self.output/'final'/v/'model.joblib')
            vectorizer=joblib.load(self.output/'final'/v/'vectorizer.joblib')
            catalog=read(self.output/'series.json')['data_dir']
            from scripts.common import read_jsonl
            text={r['source_id']:r['text'] for r in read_jsonl(Path(catalog)/'catalog.jsonl')}
            np.testing.assert_array_equal(pred['probabilities'],model.predict_proba(vectorizer.transform([text[i] for i in pred['source_ids']])))
            score=tables['test_results'].set_index('variant').loc[v,'score']
            self.assertAlmostEqual(score,training.text_metrics(pred['labels'],pred['probabilities'])['f1_macro'])
        self.assertEqual(read(self.analysis/'analysis.json')['predictions'],'new_run_only')

    def test_completed_gate_rejects_changed_checkpoint(self):
        from scripts.fastfood import train
        path=self.output/'final/A/model.joblib';before=path.read_bytes()
        try:
            path.write_bytes(before+b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):
                train.completed(self.output,train.checked_series(self.output))
        finally:path.write_bytes(before)

    def test_evaluation_cannot_overwrite_previous_predictions(self):
        from scripts.fastfood import evaluate
        with self.assertRaisesRegex(ValueError,'Test уже существует'):
            evaluate.evaluate_finals(self.output,repeats=12)


@unittest.skipUnless(importlib.util.find_spec('ultralytics'),
                     'Optional training tools not installed')
class NewDetectorSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.hagrid import train, evaluate
        cls.temporary=tempfile.TemporaryDirectory();cls.base=Path(cls.temporary.name)
        cls.output=cls.base/'models';data=technical_data('hagrid',cls.base/'data')
        cfg=train.configuration();cfg.update(epochs=1,purpose='technical_test',cpu_threads=1)
        cfg['hagrid']['train'].update(imgsz=96,batch=4,nbs=4)
        manifest=train.prepare_series(cls.output,data=data,config=cfg)
        with patch('ultralytics.YOLO',side_effect=AssertionError('Test loaded before completion')):
            with unittest.TestCase().assertRaises(FileNotFoundError):
                evaluate.evaluate_finals(cls.output,device='cpu',repeats=12)
        with redirect_stdout(StringIO()):
            for job in manifest['jobs']:train.run_one(job['variant'],job['fold'],cls.output,device='cpu')
            cls.analysis=evaluate.evaluate_finals(cls.output,device='cpu',repeats=12)

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def test_cpu_training_reload_evaluation_and_new_statistics(self):
        from scripts.compare import analyse
        from scripts.common import read_jsonl
        tables=analyse({'hagrid':self.analysis},self.base/'comparison',figures=False)
        self.assertEqual(len(tables['robustness']),35)
        self.assertEqual(len(tables['confidence_intervals']),7)
        ap=pd.read_csv(self.analysis/'ap_reconstruction.csv')
        np.testing.assert_allclose(ap.difference_pp,0,atol=1e-12)
        for v in 'ABCDE':
            folder=self.output/'test'/('clean_'+v)
            rows=read_jsonl(folder/'predictions.jsonl')
            self.assertEqual(len(rows),8)
            self.assertTrue(all(r['source_id'].startswith('smoke_hagrid_test_') for r in rows))
            fixed=read(folder/'detection_metrics.json')
            self.assertEqual(np.asarray(fixed['confusion_matrix']).shape,(5,5))
            receipt=read(self.output/(v+'_final')/'training.json')
            self.assertTrue((self.output/(v+'_final')/receipt['checkpoint']).is_file())
        self.assertEqual(read(self.analysis/'analysis.json')['ap_basis'],'validator_tp_masks')
        from scripts.experiments import safe_name
        for i in range(8):
            self.assertFalse((self.output/'shared/images'/(safe_name(f'smoke_hagrid_test_{i}')+'.png')).exists())

    def test_completion_gate_rejects_changed_weights(self):
        from scripts.hagrid import train
        receipt=read(self.output/'A_final/training.json');path=self.output/'A_final'/receipt['checkpoint']
        before=path.read_bytes()
        try:
            path.write_bytes(before+b'changed')
            with self.assertRaisesRegex(ValueError,'checkpoint'):train.completed(self.output)
        finally:path.write_bytes(before)

    def test_completed_evaluation_resumes_without_inference(self):
        from scripts.hagrid import evaluate
        before = (self.output/'test/clean_A/result.json').read_bytes()
        with patch('ultralytics.YOLO',side_effect=AssertionError('Completed inference repeated')):
            evaluate.evaluate_finals(self.output,device='cpu',repeats=12)
        self.assertEqual((self.output/'test/clean_A/result.json').read_bytes(),before)
        with self.assertRaisesRegex(ValueError,'different or unknown'):
            evaluate.evaluate_finals(self.output,noise=False,device='cpu',repeats=12)


class RealFastFoodExtensionTests(unittest.TestCase):
    def test_per_class_F_preserves_evaluation_scopes_without_test_duplicates(self):
        from scripts.common import result_table
        frame=result_table('fastfood','per_class')
        selected=frame[frame.variant.eq('F')]
        self.assertEqual(len(selected),12)
        self.assertEqual(set(selected.split),{'cv','validation'})
        self.assertFalse(selected.scope.isna().any())
        for row in selected.itertuples():self.assertEqual(row.scope,row.run.split('/')[0])

    def test_six_completed_real_F_runs_and_frozen_hyperparameters(self):
        from scripts.common import result_table
        receipt=read(ROOT/'results/fastfood/metadata/extension_F.json')
        self.assertEqual(len(receipt['jobs']),6)
        self.assertEqual(receipt['status'],'completed_with_test')
        self.assertEqual({j['train_size'] for j in receipt['jobs']},{960,1100})
        cfg=read(ROOT/'configs/fastfood_training.json')
        self.assertEqual(receipt['configuration']['fastfood'],cfg['fastfood'])
        self.assertEqual(receipt['configuration']['epochs'],50)
        epochs=result_table('fastfood','epoch_metrics')
        self.assertEqual(epochs[epochs.variant.eq('F')].groupby('run').size().tolist(),[50]*6)
        for r in receipt['representations'].values():self.assertEqual(len(r['sha256']),64)

    def test_real_membership_reuses_saved_B_and_E_without_leakage(self):
        from scripts.common import result_table
        members=pd.read_csv(ROOT/'results/fastfood/metadata/F_membership.csv').fillna('')
        split=result_table('fastfood','split_manifest').fillna('')
        original=split[split.source.eq('original')].set_index('source_id')
        for scope,part in members.groupby('scope'):
            self.assertFalse(part.source_id.duplicated().any())
            self.assertEqual(part.source.value_counts()['manual'],200)
            self.assertEqual(part.source.value_counts()['synthetic'],200)
            synthetic=part[part.source.eq('synthetic')]
            self.assertEqual(synthetic.groupby(['label','method']).size().tolist(),[50]*4)
            self.assertTrue(set(synthetic.parent_source_id)<=set(part[part.source.eq('original')].source_id))
            blocked=split[split.source.eq('original') & ~split.source_id.isin(part.source_id)]
            self.assertFalse(set(part.cv_group_id)&set(blocked.cv_group_id))
        output=ROOT/'.local/repeats/fastfood_F'
        if output.exists():
            from scripts.fastfood import train
            train.completed(output,train.checked_series(output))
            catalog,plan=train.series_data(output)
            for _,scope in train.scopes(plan):
                self.assertEqual(scope['variants']['F'],scope['variants']['B']+[i for i in scope['variants']['E'] if i not in set(scope['variants']['A'])])

    def test_nominal_CV_intervals_and_F_test_are_reproducible(self):
        from scipy.stats import t
        from scripts.common import result_table
        cv=result_table('fastfood','cv_runs')
        summary=pd.read_csv(ROOT/'results/fastfood/statistics/cv_summary.csv')
        for row in summary.itertuples():
            values=cv[cv.variant.eq(row.variant)][row.metric]
            margin=t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5)
            self.assertAlmostEqual(row.ci95_low,values.mean()-margin,places=13)
            self.assertAlmostEqual(row.ci95_high,values.mean()+margin,places=13)
        from scripts.fastfood.evaluate import test_metrics
        self.assertAlmostEqual(test_metrics()['F']['f1_macro'],.9399973332148096,places=12)

class TextPlanCompatibilityTests(unittest.TestCase):
    def test_new_six_variant_series_can_consume_frozen_legacy_plan(self):
        from scripts.fastfood import train
        from scripts import experiments as ex
        from scripts.common import run_data,write_json,sha256
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);data=technical_data('fastfood',folder/'data',cv=True)
            catalog,plan=run_data(data)
            for _,scope in train.scopes(plan):
                del scope['variants']['F'];del scope['statistics']['F']
                scope['audit']=ex.audit_scope(catalog,scope,'fastfood')
            write_json(data/'plan.json',plan);before=sha256(data/'plan.json')
            manifest=train.prepare(output=folder/'models',data=data)
            self.assertEqual(len(manifest['jobs']),18)
            self.assertEqual(sha256(data/'plan.json'),before)
            self.assertNotEqual(Path(manifest['data_dir']),data)
