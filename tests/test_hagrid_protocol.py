"""CPU unit tests: no model inference, training, diffusion or downloads."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json
import importlib.util
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from scripts.common import CLASSES, ROOT, sha256, read, read_jsonl
from scripts.hagrid import protocol as p
from scripts.hagrid import evaluate as e
from scripts.hagrid.augment import pixel_hash


def real(sid='a', group='g1', split='train', label='like'):
    return dict(source_id=sid, source='original', method='none', split=split,
                sha256='hash:'+sid, pixel_sha256='pixels:'+sid, group_id=group, cv_group_id='cv:'+group,
                user_id='user:'+sid, label=label, labels=[label], bboxes=[[.1,.2,.3,.4]],
                width=20, height=30, dhash_64='0000000000000000', path=sid+'.jpg')


def decision(a, b, value='merge_capture_session'):
    return dict(members=[[r['source_id'],r['sha256']] for r in (a,b)], decision=value)


def source_plan(parent, registry='registry', fold=1):
    return {'data_version':p.VERSION,'group_registry_sha256':registry,
            'models':{'base':{'id':'stabilityai/stable-diffusion-xl-base-1.0'}},
            'config':{'strength':.65,'hand_protection':{'enabled':True}},'jobs':[
        dict(source_id='job',parent_source_id=parent['source_id'],source_image='sources/a.jpg',
             source_sha256=parent['sha256'],source_size=[20,30],source_bbox_xywh=parent['bboxes'][0],
             requested_label=parent['label'],parent_cv_validation_fold=fold,split='train',parent_split='train',
             **{k:parent[k] for k in ('group_id','cv_group_id','user_id')},source_catalog_metadata=deepcopy(parent))]}


class ReviewedGroupingTests(unittest.TestCase):
    def test_only_reviewed_links_merge_whole_old_groups_and_descendants(self):
        a,b,c=real(),real('b','g2',label='fist'),real('c','g2')
        child=dict(deepcopy(b),source_id='child',source='synthetic',parent_source_id='b')
        original=deepcopy([a,b,c,child])
        rows=p.reviewed_groups(original,[decision(a,b)])
        self.assertEqual(len({r['group_id'] for r in rows}),1)
        self.assertEqual(len({r['cv_group_id'] for r in rows}),1)
        self.assertEqual([r['user_id'] for r in rows],[r['user_id'] for r in original])
        self.assertEqual([r['bboxes'] for r in rows],[r['bboxes'] for r in original])
        self.assertEqual(original,[a,b,c,child])
        self.assertEqual(p.reviewed_groups(rows,[decision(a,b)]),rows)

    def test_similar_background_does_not_merge_without_confirmed_link(self):
        a,b=real(),real('b','g2')
        rows=p.reviewed_groups([a,b],[decision(a,b,'unrelated')])
        self.assertEqual([r['cv_group_id'] for r in rows],[a['cv_group_id'],b['cv_group_id']])
        self.assertEqual(p.reviewed_groups([a,b],[]),[a,b])

    def test_changed_review_hash_and_cross_main_split_link_fail_closed(self):
        a,b=real(),real('b','g2')
        d=decision(a,b);d['members'][0][1]='changed'
        with self.assertRaisesRegex(ValueError,'changed'):p.reviewed_groups([a,b],[d])
        b['split']='test'
        with self.assertRaisesRegex(ValueError,'main splits'):p.reviewed_groups([a,b],[decision(a,b)])

    def test_perceptual_candidates_require_review_even_if_only_background_matches(self):
        a,b=real(),real('b','g2');thumbs={r['source_id']:np.zeros((16,16,3),np.uint8) for r in (a,b)}
        cfg=dict(near_duplicate_hamming=4,near_duplicate_rgb_mae=.06,review_hamming=8,review_rgb_mae=.1,reviewed_pairs=[])
        audit=p.near_audit([a,b],thumbs,cfg)
        self.assertTrue(audit['unresolved_pairs'])
        cfg['reviewed_pairs']=[decision(a,b,'unrelated')]
        audit=p.near_audit([a,b],thumbs,cfg)
        self.assertFalse(audit['unresolved_pairs'])
        self.assertEqual(audit['strict_pairs'][0]['review_decision'],'unrelated')

    def test_near_audit_checks_each_variant_and_fold_including_derivatives(self):
        a,b=real(),real('b','g2')
        child=dict(deepcopy(a),source_id='synthetic',source='synthetic',parent_source_id='a')
        scope=dict(evaluation=['b'],excluded_holdout=[],variants={v:['a','synthetic'] for v in 'ABCDE'},fold=3)
        pair={'members':['synthetic','b']}
        with self.assertRaisesRegex(ValueError,'Near leakage'):p.audit_near_scopes([a,b,child],{'final':scope,'cv':[]},[pair])
        pair['review_decision']='unrelated'
        self.assertEqual(len(p.audit_near_scopes([a,b,child],{'final':scope,'cv':[]},[pair])),5)


class SelectionAndExifTests(unittest.TestCase):
    def test_exact_quotas_seeded_and_input_order_independent(self):
        rows=[]
        for label in CLASSES:
            for method in ('geometric','photometric'):
                for i in range(5):
                    rows.append(dict(real(f'{label}:{method}:{i}',label=label),source='synthetic',method=method))
        first=p.select_conventional(rows,7,3)
        self.assertEqual(first,p.select_conventional(list(reversed(rows)),7,3))
        self.assertEqual(Counter((r['label'],r['method']) for r in first),{(c,m):3 for c in CLASSES for m in p.METHODS[:2]})
        self.assertNotEqual(first,p.select_conventional(rows,8,3))
        with self.assertRaisesRegex(ValueError,'quota'):p.select_conventional(rows,7,6)
        excluded=deepcopy(rows)
        for row in excluded:row['split']='test'
        with self.assertRaises(ValueError):p.select_conventional(excluded,7,1)

    def test_future_volume_control_has_25_25_150_and_50_per_class(self):
        rows=[dict(real(f'{c}:{m}:{i}',label=c),source='synthetic',method=m)
              for c in CLASSES for m in p.METHODS for i in range(60)]
        selected=p.control_rows(rows,200,7,True)
        self.assertEqual(Counter(r['method'] for r in selected),dict(geometric=25,photometric=25,generative=150))
        self.assertEqual(Counter(r['label'] for r in selected),{c:50 for c in CLASSES})
        self.assertEqual(selected,p.control_rows(list(reversed(rows)),200,7,True))

    def test_manual_pixels_use_same_exif_space_as_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'oriented.jpg';im=Image.new('RGB',(30,20),'black');im.paste('white',(0,0,10,20))
            exif=Image.Exif();exif[274]=6;im.save(path,exif=exif)
            row=dict(real(),path='oriented.jpg',width=20,height=30,sha256=sha256(path))
            with patch.object(p,'ROOT',Path(directory)):pixels,_,_=p.inspect_image(row)
            with Image.open(path) as opened:
                self.assertEqual(pixels,pixel_hash(ImageOps.exif_transpose(opened).convert('RGB')))
                self.assertNotEqual(pixels,pixel_hash(opened.convert('RGB')))


class SourcePlanAndImportTests(unittest.TestCase):
    def setUp(self):
        self.parent=real();self.folds=[dict(fold=1,evaluation=['a'])]
        self.plan=source_plan(self.parent)

    def validate(self,plan):return p.validate_source_plan(plan,[self.parent],'registry',self.folds)

    def test_current_plan_passes_old_registry_old_groups_nested_groups_and_fold_fail(self):
        self.assertTrue(self.validate(self.plan))
        for key,value in [('data_version','v1'),('group_registry_sha256','old')]:
            bad=deepcopy(self.plan);bad[key]=value
            with self.assertRaises(ValueError):self.validate(bad)
        for key,value in [('cv_group_id','old'),('group_id','old'),('parent_cv_validation_fold',2),('source_sha256','bad')]:
            bad=deepcopy(self.plan);bad['jobs'][0][key]=value
            with self.assertRaises(ValueError):self.validate(bad)
        bad=deepcopy(self.plan);bad['jobs'][0]['source_catalog_metadata']['cv_group_id']='old'
        with self.assertRaises(ValueError):self.validate(bad)

    def test_source_path_traversal_and_duplicate_parent_are_rejected(self):
        for name in ['../bad.jpg','/sources/a.jpg','sources/../../bad.jpg','sources\\bad.jpg']:
            bad=deepcopy(self.plan);bad['jobs'][0]['source_image']=name
            with self.assertRaises(ValueError):self.validate(bad)
        bad=deepcopy(self.plan);bad['jobs'].append(deepcopy(bad['jobs'][0]))
        with self.assertRaises(ValueError):self.validate(bad)

    def test_rebase_preserves_original_annotations_landmarks_and_image_hash(self):
        plan=deepcopy(self.plan);plan.update(selection={},actual_per_class={'like':1})
        plan['jobs'][0]['source_annotation']={'hand_landmarks':[[[.1,.2]]],'labels':['like','no_gesture'],'bboxes':[[.1,.2,.3,.4],[.6,.6,.1,.1]]}
        parent=deepcopy(self.parent);parent.update(group_id='new',cv_group_id='cv:new')
        release=dict(group_registry_sha256='registry',cv=self.folds)
        result=p.rebase_source_plan(plan,[parent],release,'cataloghash')
        self.assertEqual(result['jobs'][0]['source_annotation'],plan['jobs'][0]['source_annotation'])
        self.assertEqual(result['jobs'][0]['source_sha256'],plan['jobs'][0]['source_sha256'])
        self.assertEqual(result['jobs'][0]['cv_group_id'],'cv:new')
        self.assertEqual(plan['jobs'][0]['cv_group_id'],self.parent['cv_group_id'])

    def test_generated_import_rejects_unreviewed_or_stale_groups(self):
        row=dict(deepcopy(self.parent),source_id='synthetic:hagrid:sdxl:1',parent_source_id='a',source_sha256=self.parent['sha256'],annotation_status='needs_review')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'generated.jsonl'
            for changes,match in [({},'Unreviewed'),({'cv_group_id':'old'},'Stale')]:
                value=dict(row,**changes);path.write_text(json.dumps(value)+'\n')
                with self.assertRaisesRegex(ValueError,match):p.load_generative(path,{'a':self.parent},'registry',self.folds,p.configuration())

    def test_reviewed_generated_import_binds_job_plan_revision_and_parent(self):
        cfg=p.configuration()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan_path=root/'execution.json';plan_path.write_text(json.dumps(self.plan))
            value=dict(deepcopy(self.parent),source_id='synthetic:hagrid:sdxl:1',parent_source_id='a',
                       source_sha256=self.parent['sha256'],annotation_status='accepted',parent_plan_source_id='job',
                       path='.local/repeats/generated/1.png',
                       review=dict(reviewer='reviewer',reviewed_at='2026-12-18T12:00:00+00:00',gesture_valid=True,
                                   anatomy_valid=True,all_hands_reviewed=True,bbox_reviewed=True),
                       generation=dict(model=cfg['generative_model'],strength=.65,model_revision='a'*40,seed=1,
                                       parameters={'num_inference_steps':30},prompt='photo',source_plan='execution.json',
                                       source_plan_sha256=sha256(plan_path)))
            source=root/'generated.jsonl';source.write_text(json.dumps(value)+'\n')
            with patch.object(p,'ROOT',root):
                result=p.load_generative(source,{'a':self.parent},'registry',self.folds,cfg)
                self.assertEqual(result[0]['bboxes'],self.parent['bboxes'])
                self.assertEqual(result[0]['method'],'generative')
                value['generation']['source_plan_sha256']='bad';source.write_text(json.dumps(value)+'\n')
                with self.assertRaisesRegex(ValueError,'plan changed'):p.load_generative(source,{'a':self.parent},'registry',self.folds,cfg)

    def test_preview_and_historical_inputs_cannot_start_research_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.json'
            path.write_text(json.dumps({'data_version':p.VERSION,'training_ready':False}))
            with patch.object(p,'check',return_value={'passed':True}):
                with self.assertRaisesRegex(ValueError,'preview'):p.require_ready(directory)
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Historical'):p.require_ready(directory)

    def test_legacy_diffusion_cannot_run_after_v2_even_before_cuda_loading(self):
        from scripts.hagrid import generate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);version=root/'.local/repeats/hagrid_v2/plan.json'
            version.parent.mkdir(parents=True);version.write_text('{}')
            with patch.object(generate,'ROOT',root),patch.object(generate,'require_cuda',side_effect=AssertionError('CUDA loaded')):
                with self.assertRaisesRegex(ValueError,'frozen'):generate.run(root/'pilot')
                with self.assertRaisesRegex(ValueError,'frozen'):generate.prepare(root/'pilot')


class PredictionGeometryTests(unittest.TestCase):
    def test_shared_capture_copies_raw_predictions_and_exact_validator_masks(self):
        from scripts.experiments import safe_name
        row=real();name=safe_name(row['source_id'])+'.jpg';collected=[];statistics=[]
        pred=dict(bboxes=np.array([[8.,2.,1.,6.]]),cls=np.array([0]),conf=np.array([.8]))
        stat=dict(im_name=name,tp=np.zeros((1,10),bool),conf=np.array([.8]),pred_cls=np.array([0]),target_cls=np.array([0]))
        metrics=SimpleNamespace(update_stats=lambda value:None)
        def original(predictions,batch):
            metrics.update_stats(stat)
            predictions[0]['bboxes'].fill(0)
        def in_place_scale(prediction,batch):
            prediction['bboxes'][:]=np.clip(prediction['bboxes'],0,20)
            return prediction
        validator=SimpleNamespace(metrics=metrics,update_metrics=original,
            _prepare_batch=lambda batch:[dict(imgsz=(20,20),ori_shape=(20,20),ratio_pad=None,im_file=name)],
            scale_preds=in_place_scale)
        e.attach_validator_capture(validator,[row],collected,statistics)
        validator.update_metrics([pred],{})
        self.assertEqual(collected[0]['xyxy_model_input'],[[8,2,1,6]])
        self.assertEqual(collected[0]['geometry']['model_input']['inverted'],1)
        stat['tp'][:]=True
        self.assertFalse(statistics[0]['tp'].any())
        with self.assertRaises(ValueError):e.attach_validator_capture(validator,[row],[],[])

    def test_inverted_degenerate_and_nonfinite_are_diagnosed_without_repair(self):
        boxes=np.array([[8,2,1,6],[1,1,1,2],[0,0,2,3],[np.nan,1,2,3]])
        before=boxes.copy();result=e.geometry_report(boxes)
        self.assertEqual(result,dict(boxes=4,nonfinite=1,inverted=1,degenerate=1))
        np.testing.assert_array_equal(boxes,before)
        with self.assertRaises(ValueError):e.geometry_report([[1,2,3]])

    def test_unletterbox_preserves_negative_and_inverted_coordinates_and_input(self):
        prepared=dict(imgsz=(40,40),ori_shape=(20,40),ratio_pad=((1.,1.),(0.,10.)))
        raw=np.array([[-2,5,8,20],[8,12,1,18]],float);before=raw.copy()
        actual=e.native_unclipped_boxes(raw,prepared)
        np.testing.assert_array_equal(actual,[[-2,-5,8,10],[8,2,1,8]])
        np.testing.assert_array_equal(raw,before)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('ultralytics'),
                         'Optional requirements-training.txt not installed')
    def test_negative_l1_distances_can_invert_raw_boxes_and_clipping_can_collapse(self):
        import torch
        from ultralytics.utils.tal import dist2bbox
        from ultralytics.utils.ops import clip_boxes
        box=dist2bbox(torch.tensor([[-2.,1.,-2.,1.]]),torch.tensor([[5.,5.]]),xywh=False)
        self.assertEqual(e.geometry_report(box.numpy())['inverted'],1)
        outside=torch.tensor([[-4.,1.,-1.,5.]])
        self.assertEqual(e.geometry_report(outside.numpy())['degenerate'],0)
        self.assertEqual(e.geometry_report(clip_boxes(outside.clone(),(10,10)).numpy())['degenerate'],1)

    def test_export_retains_raw_invalid_and_clipped_boxes_with_aligned_classes(self):
        pred={'bboxes':np.array([[8.,2.,1.,6.],[-5,1,-1,4]]),'conf':np.array([.7,.8]),'cls':np.array([0,1])}
        prepared=dict(imgsz=(20,20),ori_shape=(20,20),ratio_pad=None)
        scaled=dict(bboxes=np.clip(pred['bboxes'],0,20))
        actual=e.export_prediction(pred,prepared,real(),scaled)
        self.assertEqual(actual['xyxy_model_input'],pred['bboxes'].tolist())
        self.assertEqual(actual['geometry']['model_input']['inverted'],1)
        self.assertEqual(actual['geometry']['native_clipped']['degenerate'],1)
        self.assertEqual(actual['class_id'],[0,1])
        np.testing.assert_array_equal(pred['bboxes'],[[8,2,1,6],[-5,1,-1,4]])

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('ultralytics'),
                         'Optional requirements-training.txt not installed')
    def test_ap_exact_masks_and_geometry_have_separate_roles(self):
        from ultralytics.utils.metrics import ap_per_class
        records=[]
        for i in range(4):
            tp=np.zeros((2,10),bool);tp[0,:]=True
            records.append(dict(source_id=str(i),tp=tp,conf=np.array([.8,.8]),pred_cls=np.array([i,i]),target_cls=np.array([i])))
        expected=ap_per_class(*[np.concatenate([r[k] for r in records]) for k in ('tp','conf','pred_cls','target_cls')])[5]
        np.testing.assert_array_equal(e.verify_ap_records(records,list('0123'),expected),expected)
        with self.assertRaises(ValueError):e.verify_ap_records(records+records[:1],list('0123'),expected)
        with self.assertRaises(ValueError):e.verify_ap_records(records,list('01234'),expected)
        with self.assertRaises(AssertionError):e.verify_ap_records(records,list('0123'),expected+.01)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('ultralytics'),
                         'Optional requirements-training.txt not installed')
    def test_export_unletterbox_matches_framework_for_rounding_and_ratio_pad(self):
        import torch
        from ultralytics.utils.ops import scale_boxes
        for prepared in [dict(imgsz=(320,320),ori_shape=(683,512),ratio_pad=None),
                         dict(imgsz=(320,320),ori_shape=(683,512),ratio_pad=((.469,.468),(40.,0.)))]:
            raw=np.array([[100,100,200,250]],dtype=np.float64)
            expected=scale_boxes(prepared['imgsz'],torch.from_numpy(raw.copy()),prepared['ori_shape'],prepared['ratio_pad']).numpy()
            np.testing.assert_allclose(e.native_unclipped_boxes(raw,prepared),expected,rtol=0,atol=1e-12)


class NewGraphTests(unittest.TestCase):
    def frame(self):
        records=[]
        for fold in [1,2,3,4,5,None]:
            for epoch in [1,2,3]:
                records.append(dict(run=f'A_{fold}',variant='A',fold=fold,epoch=epoch,map50_95_full=.1*epoch,
                                    **{f'{phase}/{part}_loss':3/epoch+(fold or 0)*.01 for phase in ('train','val') for part in ('box','cls','l1')}))
        return pd.DataFrame(records)

    def test_means_sd_and_actual_epoch_points_no_interpolation(self):
        from scripts.visualization import hagrid_epoch_summary
        frame=self.frame();summary=hagrid_epoch_summary(frame)
        self.assertEqual(summary.loc[('A',2),('map50_95_full','mean')],.2)
        self.assertEqual(summary.loc[('A',2),('map50_95_full','count')],5)
        self.assertAlmostEqual(summary.loc[('A',2),('train/box_loss','std')],np.std([1.51,1.52,1.53,1.54,1.55],ddof=1))
        with self.assertRaises(ValueError):hagrid_epoch_summary(frame.drop(index=0))
        with self.assertRaises(ValueError):hagrid_epoch_summary(pd.concat([frame,frame.iloc[:1]]))
        duplicate=frame.iloc[:1].copy();duplicate['run']='different_file_same_fold'
        with self.assertRaisesRegex(ValueError,'variant/fold'):hagrid_epoch_summary(pd.concat([frame,duplicate]))

    def test_new_plots_render_in_memory_and_draw_observed_variation(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.visualization import hagrid_learning_curves
        figures=hagrid_learning_curves(frame=self.frame())
        try:
            for fig in figures.values():
                memory=BytesIO();fig.savefig(memory,format='png');self.assertGreater(memory.tell(),1000)
            self.assertTrue(figures['quality'].axes[0].collections)
            for line in figures['quality'].axes[0].lines:self.assertEqual(list(line.get_xdata()),[1,2,3])
        finally:
            for fig in figures.values():plt.close(fig)


@unittest.skipUnless((p.DEFAULT/'audit.json').exists(),'V2 local release not prepared')
class LocalVersionTests(unittest.TestCase):
    def test_research_series_refuses_preview_or_historical_data_before_model_loading(self):
        from scripts.hagrid import train
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'models'
            with patch('scripts.training.fresh_yolo',side_effect=AssertionError('Model loaded')):
                with self.assertRaisesRegex(ValueError,'preview'):train.prepare_series(output)
                with self.assertRaisesRegex(ValueError,'Historical'):
                    train.prepare_series(output,data=ROOT/'data/processed/experiments/hagrid')
            self.assertFalse(output.exists())

    def test_version_keeps_main_splits_manual_boxes_quotas_and_fresh_sdxl_groups(self):
        self.assertTrue(p.check(verify_images=False)['passed'])
        rows=read_jsonl(p.DEFAULT/'catalog.jsonl');plan=read(p.DEFAULT/'plan.json');audit=read(p.DEFAULT/'audit.json')
        old={r['source_id']:r for r in read_jsonl(ROOT/'data/processed/experiments/hagrid/catalog.jsonl')}
        self.assertEqual(len(audit['manual_pixel_hashes_normalized']),31)
        self.assertEqual(sum(len(r['bboxes']) for r in rows if r['source']=='manual'),203)
        for row in rows:
            if row['source']=='manual':self.assertEqual(row['bboxes'],old[row['source_id']]['bboxes'])
            if row['source']=='original':self.assertEqual(row['split'],old[row['source_id']]['split'])
        for path in (p.DEFAULT/'sdxl').glob('plan_*.json'):
            self.assertTrue(p.validate_source_plan(read(path),rows,plan['group_registry_sha256'],plan['cv']))
        with self.assertRaises(ValueError):
            p.validate_source_plan(read(ROOT/'.local/repeats/hagrid_sdxl_bulk_sources_v1/plan.json'),rows,plan['group_registry_sha256'],plan['cv'])


class EmbeddedHistoricalConfigurationTests(unittest.TestCase):
    def test_exact_archived_bytes_keep_frozen_manifest_hash(self):
        expected='e881d0fb40cead58dd75ccde9e008dc139ce6a123b60033e87cf708f19ea6ed0'
        self.assertEqual(p.input_digest(p.CONFIG),expected)
        self.assertEqual(p.configuration()['generative_model'],'stabilityai/stable-diffusion-xl-base-1.0')

    def test_byte_change_is_not_hidden_by_semantically_identical_json(self):
        before=p.configuration();digest=p.input_digest(p.CONFIG)
        with patch.object(p,'FROZEN_CONFIG_TEXT',p.FROZEN_CONFIG_TEXT+' '):
            self.assertEqual(p.configuration(),before)
            self.assertNotEqual(p.input_digest(p.CONFIG),digest)


if __name__ == '__main__':
    unittest.main()
