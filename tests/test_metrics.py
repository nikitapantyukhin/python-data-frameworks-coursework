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
import contextlib, io, json, math, tempfile, unittest
import importlib.util
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import log_loss
from scripts import metrics as a, training
from scripts.fastfood import quality
from scripts.hagrid import quality as image_quality
from scripts.common import ROOT, read, result_table
class MetricsTests(unittest.TestCase):
    def test_binary_and_macro_metrics_and_class_order(self):
        y = [0, 0, 1, 1]
        p = np.array([[.9, .1], [.2, .8], [.4, .6], [.3, .7]])
        m = training.text_metrics(y, p)
        self.assertEqual(m['confusion_matrix'], [[1, 1], [0, 2]])
        self.assertEqual(m['accuracy'], .75)
        self.assertAlmostEqual(m['precision'], 2 / 3)
        self.assertEqual(m['recall'], 1)
        self.assertAlmostEqual(m['f1_macro'], (2 / 3 + .8) / 2)
        self.assertAlmostEqual(m['f1_negative'], 2 / 3)
        self.assertAlmostEqual(m['f1_positive'], .8)
        self.assertAlmostEqual(m['log_loss'], log_loss(y, p))

    def test_invalid_probabilities_fail_closed(self):
        for p in ([[float('nan'), .5]], [[-.1, 1.1]], [[.4, .4]], [[1, 0, 0]]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                training.text_metrics([0], p)

    def test_missing_predicted_class_is_finite(self):
        m = training.text_metrics([0, 1], [[1., 0.], [1., 0.]])
        self.assertEqual(m['f1_positive'], 0)
        self.assertTrue(np.isfinite(m['log_loss']))
def fixture():
    truth=[];pred=[]
    for i,c in enumerate(a.CLASSES):
        truth.append({'source_id':str(i),'cv_group_id':str(i),'labels':[c],
                      'bboxes':[[.1,.1,.4,.4]],'width':100,'height':100})
        pred.append({'source_id':str(i),'cv_group_id':str(i),'class_id':[i],
                     'xyxyn':[[.1,.1,.5,.5]],'confidence':[.8]})
    return truth,pred
class DetectionStatisticsTests(unittest.TestCase):
    def test_sample_sd_ddof_one(self):
        self.assertAlmostEqual(a.sample_sd([1,2,3]),1)
        with self.assertRaises(ValueError): a.sample_sd([1])

    def test_degradation_percent_and_percentage_points(self):
        self.assertEqual(a.degradation(.8,.6)['absolute_drop_pp'],20.000000000000007)
        self.assertAlmostEqual(a.degradation(.8,.6)['relative_drop_percent'],25)
        self.assertIsNone(a.degradation(0,.1)['relative_drop_percent'])
        self.assertLess(a.degradation(.6,.8)['absolute_drop_pp'],0)

    def test_missing_duplicate_or_mismatched_groups_rejected(self):
        truth,pred=fixture()
        for values in [pred[:-1],pred+[pred[0]],deepcopy(pred)]:
            if len(values)==4:values[0]['cv_group_id']='other'
            with self.assertRaises(ValueError):a.check_prediction_rows(truth,values)

    def test_fixed_metrics_and_class_confusion(self):
        truth,pred=fixture();pred[0]['class_id']=[1]
        fixed=a.fixed_recompute(truth,pred)
        self.assertEqual(fixed['tp_fp_fn'],[3,1,1])
        self.assertEqual(fixed['confusion_matrix'][0][1],1)
        self.assertAlmostEqual(fixed['f1'],.75)

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Optional training tools not installed')
    def test_ap_perfect_and_missed_objects_not_image_average(self):
        truth,pred=fixture()
        groups=a.prepare_ap(truth,pred)
        np.testing.assert_allclose(a.resampled_ap(groups,list(groups)),1)
        extra=deepcopy(truth[0]);extra['source_id']='extra'
        extra_pred={'source_id':'extra','cv_group_id':'0','class_id':[],'xyxyn':[],'confidence':[]}
        groups=a.prepare_ap(truth+[extra],pred+[extra_pred])
        self.assertAlmostEqual(a.resampled_ap(groups,list(groups))[0,0],51/101)

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Optional training tools not installed')
    def test_repeated_group_equals_fresh_virtual_images_with_all_gt(self):
        truth,pred=fixture()
        pred[0]['confidence']=[.9,.85];pred[0]['class_id']=[0,0]
        pred[0]['xyxyn']=[[.6,.6,.8,.8],[.1,.1,.5,.5]]
        groups=a.prepare_ap(truth,pred);selected=['0','0','1','2','3']
        repeated=a.resampled_ap(groups,selected)
        virtual_gt=[];virtual_pred=[]
        for j,g in enumerate(selected):
            for gt,pr in zip(truth,pred):
                if gt['cv_group_id']==g:
                    gt=deepcopy(gt);pr=deepcopy(pr)
                    gt['source_id']=pr['source_id']=str(j)+'/'+gt['source_id']
                    gt['cv_group_id']=pr['cv_group_id']=str(j)+'/'+g
                    virtual_gt.append(gt);virtual_pred.append(pr)
        independent=a.prepare_ap(virtual_gt,virtual_pred)
        np.testing.assert_array_equal(repeated,a.resampled_ap(independent,list(independent)))

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Optional training tools not installed')
    def test_bootstrap_paired_identical_models_and_seed(self):
        truth,pred=fixture();groups=a.prepare_ap(truth,pred)
        # One group contains all classes so no replicate can omit a class.
        packed=tuple(np.concatenate([v[k] for v in groups.values()]) for k in range(4))
        missed=(np.zeros_like(packed[0]),*packed[1:])
        models={v:{'good':packed,'missed':missed} for v in 'ABCDE'}
        keys,draws,maps=a.bootstrap_ap(models,repeats=20)
        self.assertGreater(np.ptp(maps[:,0]),0)
        np.testing.assert_array_equal(maps[:,0],maps[:,1])
        np.testing.assert_array_equal(maps[:,0]-maps[:,1],np.zeros(20))
        np.testing.assert_array_equal(draws,a.bootstrap_ap(models,repeats=20)[1])
        self.assertTrue(any(len(set(row))<2 for row in draws))
        models['E']={'other':packed}
        with self.assertRaises(ValueError):a.bootstrap_ap(models,repeats=5)

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Optional training tools not installed')
    def test_clipping_loses_information_needed_for_validator_ap(self):
        truth,pred=fixture()
        truth[0]['bboxes']=[[.7,.1,.3,.4]]
        pred[0]['xyxyn']=[[.7,.1,1.2,.5]]
        raw=a.prepare_ap(truth,pred)
        pred[0]['xyxyn'][0][2]=1.0
        clipped=a.prepare_ap(truth,pred)
        self.assertEqual(a.resampled_ap(raw,list(raw))[0,5],0)
        self.assertEqual(a.resampled_ap(clipped,list(clipped))[0,5],1)

class SummaryTests(unittest.TestCase):
    def test_all_saved_metrics_and_intervals(self):
        from scripts.compare import validate_results
        tables=validate_results();self.assertEqual(len(tables['confidence_intervals']),19)
        lookup=tables['confidence_intervals'].set_index(['dataset','comparison'])
        self.assertEqual(lookup.loc[('fastfood','B-E'),'effect'],'positive')
        self.assertEqual(lookup.loc[('hagrid','B-E'),'effect'],'negative')
        for ds in ['fastfood','hagrid']:self.assertEqual(lookup.loc[(ds,'D-C'),'effect'],'uncertain')

    def test_zero_boundary_and_unrounded_differences(self):
        for lo,hi in [(0,1),(-1,0),(-1,1)]:self.assertEqual(a.interval_effect(lo,hi),'uncertain')
        with self.assertRaises(ValueError):a.interval_effect(1,-1)
        frame=result_table('fastfood','test_models').set_index('variant')
        self.assertAlmostEqual(100*(frame.loc['B','f1_macro']-frame.loc['A','f1_macro']),3.342025357715306)

    def test_text_predictions_reproduce_saved_test(self):
        from scripts.fastfood.evaluate import test_metrics
        expected=result_table('fastfood','test_models').set_index('variant')
        for v,r in test_metrics().items():
            for key in ['f1_macro','accuracy','precision','recall','log_loss']:self.assertAlmostEqual(r[key],expected.loc[v,key],places=13)

    def test_detector_predictions_reproduce_fixed_metrics(self):
        from scripts.hagrid.evaluate import test_metrics
        expected=result_table('hagrid','test_models').set_index('variant')
        for v,r in test_metrics().items():
            for key,value in r.items():self.assertAlmostEqual(value,expected.loc[v,key],places=13)

    def test_ppl_uses_token_weighted_nll(self):
        saved=quality.saved_perplexity().set_index('group');actual=quality.perplexity_from_saved_nll()
        for group,value in actual.items():self.assertAlmostEqual(value,saved.loc[group,'corpus_ppl'],places=10)
        self.assertAlmostEqual(quality.perplexity_from_nll(10,5),math.exp(2))
        self.assertIsNone(quality.perplexity_from_nll(1,0))

    def test_window_targets_count_every_token_once(self):
        tokens=list(range(50));windows=quality.token_windows(tokens,99,10,5)
        targets=[t for _,labels in windows for t in labels if t!=-100]
        self.assertEqual(targets,tokens)

    def test_lexical_change_and_mattr(self):
        self.assertEqual(quality.mattr(['a','b','a','b'],2),1)
        self.assertEqual(quality.aligned_change('еда вкусная','еда вкусная')['word_change_fraction'],0)
        self.assertGreater(quality.aligned_change('еда вкусная','еда холодная')['word_change_fraction'],0)

    def test_fid_formula_and_invalid_inputs(self):
        values=np.array([[0,1],[1,0],[1,1]],float)
        self.assertAlmostEqual(image_quality.fid_from_features(values,values),0,places=10)
        self.assertAlmostEqual(image_quality.fid_from_features(values,values+2),8,places=10)
        with self.assertRaises(ValueError):image_quality.gaussian_statistics([[1,float('nan')],[1,1]])
        self.assertEqual(image_quality.js_divergence([1,0],[1,0]),0)

    def test_sample_sd_and_group_blocks(self):
        self.assertAlmostEqual(a.sample_sd([.7,.8,.9]),.1)
        y=np.array([0,1,1,0]);groups=np.array(['a','a','b','c']);p=np.eye(2)[[0,1,0,2-2]]
        keys,draws,scores=a.bootstrap_f1(y,[p,p],groups,repeats=20,seed=42)
        np.testing.assert_array_equal(scores[:,0],scores[:,1]);self.assertEqual(draws.shape,(20,3))

@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch not installed")
class PerplexityTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

    def test_long_windows_score_each_token_once_and_keep_context(self):
        tokens=list(range(1,24))
        windows=quality.token_windows(tokens,0,5,2)
        self.assertTrue(all(len(ids)<=5 for ids,_ in windows))
        scored=[t for _,labels in windows for t in labels if t!=-100]
        self.assertEqual(scored,tokens)
        self.assertEqual(windows[1][1][:3],[-100,-100,-100])
        self.assertEqual(quality.token_windows([],0,5,2),[])
        self.assertEqual(quality.token_windows([2],0,5,2),[([0,2],[-100,2])])
        with self.assertRaises(ValueError):
            quality.token_windows([1],0,5,5)

    def test_padding_excluded_and_actual_pad_id_token_still_scored(self):
        class Uniform(torch.nn.Module):
            def forward(self,input_ids,attention_mask,use_cache=False):
                self.mask=attention_mask
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape,4)))
        model=Uniform()
        windows=[([0,1,2,3],[-100,1,2,3]),([0,0],[-100,0])]
        values=quality.batch_nll(model,windows,pad_id=0)
        self.assertEqual([n for _,n in values],[3,1])
        self.assertAlmostEqual(values[0][0],3*math.log(4),places=6)
        self.assertAlmostEqual(values[1][0],math.log(4),places=6)
        self.assertEqual(model.mask.tolist(),[[1,1,1,1],[1,1,0,0]])

    def test_logits_are_shifted_exactly_once(self):
        class Fixed(torch.nn.Module):
            def forward(self,input_ids,attention_mask,use_cache=False):
                probabilities=torch.tensor([[.1,.7,.1,.1],[.1,.1,.7,.1],[.7,.1,.1,.1]])
                return SimpleNamespace(logits=probabilities.log().unsqueeze(0))
        nll,count=quality.batch_nll(Fixed(),[([0,1,2],[-100,1,2])],0)[0]
        self.assertEqual(count,2)
        self.assertAlmostEqual(nll,-2*math.log(.7),places=6)


@unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'Optional training tools not installed')
class ValidatorStatisticsPersistenceTests(unittest.TestCase):
    def test_exact_tp_masks_survive_clipping_and_empty_predictions(self):
        from ultralytics.utils.metrics import ap_per_class
        records=[]
        for i in range(4):
            tp=np.zeros((2,10),bool);tp[0,:i+2]=True
            records.append(dict(source_id=str(i),cv_group_id='all',tp=tp,conf=[.8,.8],
                                pred_cls=[i,i],target_cls=[i]))
        records.append(dict(source_id='empty',cv_group_id='all',tp=np.zeros((0,10),bool),
                            conf=[],pred_cls=[],target_cls=[0]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'stats.npz';a.save_ap_statistics(path,records)
            ids,actual=a.ap_from_statistics(path)
            expected=ap_per_class(np.concatenate([r['tp'] for r in records]),
                np.concatenate([r['conf'] for r in records]),np.concatenate([r['pred_cls'] for r in records]),
                np.concatenate([r['target_cls'] for r in records]))
            np.testing.assert_array_equal(ids,expected[6]);np.testing.assert_array_equal(actual,expected[5])
            groups=a.load_ap_groups(path)
            self.assertEqual(groups['all'][0].shape,(8,10));self.assertEqual(len(groups['all'][3]),5)
            np.testing.assert_array_equal(a.resampled_ap(groups,['all']),actual)
            self.assertGreater(actual.mean(),0);self.assertLess(actual.mean(),1)


class QualityRecomputationTests(unittest.TestCase):
    def test_small_shared_text_projection_is_computed_from_train_representation(self):
        rows=[]
        for group in ['Original Train','Manual','Synonym','LLM']:
            for i in range(4):
                rows.append(dict(source_id=f'{group}{i}',parent_source_id=f'Original Train{i}',
                    dataset=group,label=i%2,text=f'обычный отзыв номер {i} '+('вкусно хорошо' if i%2 else 'плохо холодно')+' '+group))
        cfg=quality.load_config();cfg['tsne']=dict(cfg['tsne'],perplexity=3,max_iter=300)
        with tempfile.TemporaryDirectory() as d:
            quality.tsne(cfg,pd.DataFrame(rows),Path(d))
            coords=pd.read_csv(Path(d)/'tsne_coordinates.csv')
            self.assertEqual(len(coords),16);self.assertTrue(np.isfinite(coords[['x','y']]).all().all())
            self.assertEqual(read(Path(d)/'tsne_protocol.json')['svd_fit_on'],'Original Train only')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch not installed')
    def test_inception_input_keeps_the_frozen_exif_rgb_resize_rule(self):
        import torch
        import torch.nn.functional as functional
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'input.png';pixels=np.arange(4*6*3,dtype=np.uint8).reshape(4,6,3)
            Image.fromarray(pixels).save(path)
            index,actual=image_quality.ImageFeaturesDataset([{'path':str(path)}])[0]
            expected=functional.interpolate(torch.from_numpy(pixels).permute(2,0,1).float()[None]/255,
                size=(299,299),mode='bilinear',align_corners=False,antialias=False)[0]
            self.assertEqual(index,0);torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_fid_feature_cache_rejects_another_protocol_or_incomplete_arrays(self):
        from scripts.common import write_json
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);write_json(out/'features_index.json',{'signature':'one','rows':[{'source_id':'a'}]})
            np.save(out/'inception_features.npy',np.ones((1,2048),dtype='float32'))
            np.save(out/'features_done.npy',np.array([False]))
            with self.assertRaisesRegex(ValueError,'Stale'):image_quality.load_feature_cache(out,'other')
            with self.assertRaisesRegex(ValueError,'Incomplete'):image_quality.load_feature_cache(out,'one')

    def test_native_image_and_hand_statistics_use_the_original_crop_rule(self):
        from scripts.common import sha256
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'input.png';pixels=np.zeros((10,20,3),dtype=np.uint8)
            pixels[:,10:]=255;Image.fromarray(pixels).save(path)
            row=dict(source_id='original',parent_source_id='original',dataset='Original Train',
                path=str(path),sha256=sha256(path),width=20,height=10,labels=['palm'],bboxes=[[.5,0,.5,1]])
            images,boxes=image_quality.characteristics([row])
            self.assertEqual(images.iloc[0].brightness,.5)
            self.assertEqual(images.iloc[0].hand_brightness,1)
            self.assertEqual(images.iloc[0].hand_bright_fraction,1)
            self.assertEqual(boxes.iloc[0].area,.5)
            self.assertFalse(images.iloc[0].validation_errors)

class SixModelBootstrapTests(unittest.TestCase):
    def test_point_dictionary_order_does_not_change_intervals(self):
        points={v:float(i)/10 for i,v in enumerate('ABCDEF')}
        scores=np.array([list(points.values()),list(points.values())])
        expected=a.paired_intervals(scores,points)
        reversed_points=dict(reversed(list(points.items())))
        pd.testing.assert_frame_equal(expected,a.paired_intervals(scores,reversed_points))
        frame=pd.DataFrame(scores,columns=list(points))
        pd.testing.assert_frame_equal(expected,a.paired_intervals(frame[list(reversed_points)],reversed_points))

    def test_required_comparisons_and_saved_F_draws_recompute(self):
        from sklearn.metrics import f1_score
        from scripts.fastfood.evaluate import predictions
        from scripts.metrics import paired_intervals
        with np.load(ROOT/'results/fastfood/statistics/bootstrap_samples_AF.npz') as data:
            draws=data['group_draws'];groups=data['group_keys'];scores=data['f1_macro']
        records={v:predictions(v) for v in 'ABCDEF'}
        points={v:a.text_metrics(p['labels'],p['probabilities'])['f1_macro'] for v,p in records.items()}
        intervals=paired_intervals(scores,points)
        self.assertEqual(set(intervals.comparison),{'B-A','C-A','D-A','E-A','B-E','D-C','D-B','F-A','F-B','F-E','D-F','C-E'})
        for col,v in enumerate('ABCDEF'):
            p=records[v];indices=[np.flatnonzero(p['group_ids']==g) for g in groups]
            for i,draw in enumerate(draws[:20]):
                selected=np.concatenate([indices[k] for k in draw])
                actual=f1_score(p['labels'][selected],p['probabilities'][selected].argmax(axis=1),average='macro',labels=[0,1],zero_division=0)
                self.assertAlmostEqual(actual,scores[i,col],places=14)
        with np.load(ROOT/'results/fastfood/statistics/bootstrap_samples.npz') as old:
            np.testing.assert_array_equal(draws,old['group_draws'])
            np.testing.assert_allclose(scores[:,:5],old['f1_macro'],atol=1e-15,rtol=0)
