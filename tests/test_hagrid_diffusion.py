"""CPU-only trial planning/transaction tests. All model outputs are mocked in /tmp."""
from collections import Counter, namedtuple
from copy import deepcopy
from pathlib import Path
import json
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np
from PIL import Image
from scripts.common import CLASSES, read, sha256, write_jsonl
from scripts.hagrid import generate as g


def keypoints(x=.2, y=.3):
    return [[x + (i % 5)*.02, y + (i // 5)*.02] for i in range(21)]


class FakePose:
    def control(self, image, guide):
        return Image.new('RGB', image.size), {'target_hand': keypoints()}

    def proposals(self, image, control):
        return [{'bbox': [.6,.6,.1,.1], 'label': None, 'method': 'test_detector'}], {'hands': [keypoints(.6,.6)]}


class FakeBackend:
    def __init__(self):
        self.pose = FakePose(); self.calls = 0

    def generate(self, job, pose):
        self.calls += 1
        image = Image.new('RGB', pose.size, 'grey'); image.paste('white', (0,0,10,10))
        return image, {'diffusion_seconds': 0., 'cuda_peak_allocated_bytes': 0,
                       'cuda_peak_reserved_bytes': 0, 'safety_filtered': False}


class DiffusionTrialTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.root = Path(self.temporary.name)
        self.patch_root = patch.object(g, 'ROOT', self.root); self.patch_root.start()
        self.output = self.root/'.local/repeats/trial'
        self.rows = []
        for label in CLASSES:
            for i, (source, split) in enumerate([('original','train')]*3 + [('original','validation'),
                                                ('original','test'),('manual','train'),('synthetic','train')]):
                path = Path('data/raw/hagrid')/label/f'{i}.jpg'
                (self.root/path).parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB',(20,30),(i*25,50,80)).save(self.root/path)
                self.rows.append(dict(source_id=f'{source}:{label}:{i}',source=source,split=split,
                    label=label,labels=[label],bboxes=[[.1,.2,.3,.4]],path=path.as_posix(),
                    width=20,height=30,sha256=sha256(self.root/path),group_id=f'g:{label}:{i}',cv_group_id=f'cv:{label}:{i}'))
        write_jsonl(self.root/'data/processed/experiments/hagrid/catalog.jsonl', self.rows)
        for name in ['scripts/hagrid/generate.py','scripts/common.py','scripts/metrics.py','requirements-diffusion.txt']:
            path = self.root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('test fixture\n')

    def tearDown(self):
        self.patch_root.stop(); self.temporary.cleanup()

    def prepare(self):
        return g.prepare(self.output, per_class=2)

    def test_selects_only_unique_original_train_parents(self):
        selected = g.select_sources(self.rows, 2, 17)
        self.assertEqual(len(selected), 8)
        self.assertEqual(Counter(r['label'] for r in selected), {c:2 for c in CLASSES})
        self.assertTrue(all(r['source']=='original' and r['split']=='train' for r in selected))
        self.assertEqual(len({r['source_id'] for r in selected}), 8)
        self.assertEqual([r['label'] for r in selected[:4]], list(CLASSES))

    def test_selection_is_seeded_and_input_order_independent(self):
        first = g.select_sources(self.rows, 2, 17)
        self.assertEqual(first, g.select_sources(list(reversed(self.rows)), 2, 17))
        self.assertNotEqual(first, g.select_sources(self.rows, 2, 18))

    def test_duplicate_ids_insufficient_volume_and_zero_count_fail(self):
        for rows, count in [(self.rows+self.rows[:1],2),(self.rows,4),(self.rows,0)]:
            with self.subTest(count=count), self.assertRaises(ValueError):g.select_sources(rows,count,17)

    def test_twenty_prompts_per_class_vary_attributes_and_keep_gesture(self):
        for label in CLASSES:
            prompts = [g.prompt_for(label,i,17) for i in range(20)]
            self.assertEqual(len(set(prompts)),20)
            self.assertTrue(all(g.GESTURES[label] in text for text in prompts))
            for choices in [g.PEOPLE,g.CLOTHES,g.BACKGROUNDS,g.LIGHTS]:
                self.assertGreaterEqual(sum(any(value in text for text in prompts) for value in choices),4)

    def test_prepare_is_idempotent_and_does_not_load_model_libraries(self):
        with patch.object(g,'Backend',side_effect=AssertionError('model loader reached')):
            first = self.prepare()
            hashes = {p.relative_to(self.output):sha256(p) for p in self.output.rglob('*') if p.is_file()}
            second = self.prepare()
        self.assertEqual(first,second)
        self.assertEqual(hashes,{p.relative_to(self.output):sha256(p) for p in self.output.rglob('*') if p.is_file()})
        self.assertEqual(g.status(self.output)['generated'],0)
        self.assertEqual(len(list((self.output/'sources').iterdir())),8)

    def test_source_groups_and_bytes_are_preserved(self):
        plan = self.prepare(); originals = {r['source_id']:r for r in self.rows}
        for job in plan['jobs']:
            parent = originals[job['parent_source_id']]
            self.assertEqual((self.output/job['source_image']).read_bytes(),(self.root/parent['path']).read_bytes())
            self.assertEqual(job['group_id'],parent['group_id']);self.assertEqual(job['cv_group_id'],parent['cv_group_id'])

    def test_changed_configuration_requires_new_directory(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError,'configuration changed'):g.prepare(self.output,per_class=2,steps=26)

    def test_transfer_needs_only_bundle_and_identical_code_not_original_catalog(self):
        plan = self.prepare(); transferred = self.root/'partner'
        target = transferred/'.local/repeats/trial';shutil.copytree(self.output,target)
        for name in plan['code_sha256']:
            dest=transferred/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(self.root/name,dest)
        with patch.object(g,'ROOT',transferred):self.assertEqual(g.load_plan(target)[1],plan)
        self.assertFalse((transferred/'data').exists())

    def test_modified_source_copy_and_code_are_rejected(self):
        plan=self.prepare();path=self.output/plan['jobs'][0]['source_image'];original=path.read_bytes()
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Source copy changed'):g.load_plan(self.output)
        path.write_bytes(original);(self.root/'scripts/common.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'code/dependencies changed'):g.load_plan(self.output)

    def test_protected_directories_and_path_escape_are_rejected(self):
        for path in [self.root/'data/new',self.root/'results/new',self.root/'scripts/new']:
            with self.subTest(path=path),self.assertRaises(ValueError):g.trial_directory(path)
            self.assertFalse(path.exists())
        with self.assertRaises(ValueError):g.artifact_path(self.output,'../../data/file')

    def test_letterbox_preserves_aspect_and_accounts_for_exif(self):
        image=Image.new('RGB',(20,30));image.getexif()[274]=6
        canvas,transform=g.letterbox(image,512)
        self.assertEqual(canvas.size,(512,512));self.assertEqual(transform['oriented_size'],[30,20])
        width,height=transform['resized_size'];self.assertEqual(width,512);self.assertEqual(height,341)
        box=g.box_on_canvas([0,0,1,1],transform)
        np.testing.assert_allclose(box,[0,85/512,1,341/512])

    def test_proposal_boxes_use_detected_points_and_stay_inside_frame(self):
        points=keypoints(.92,.9)
        box=g.hand_bbox(points)
        self.assertIsNotNone(box)
        x,y,w,h=box;self.assertTrue(x>=0 and y>=0 and w>0 and h>0 and x+w<=1 and y+h<=1)
        self.assertIsNone(g.hand_bbox([None]*21))
        self.assertIsNone(g.hand_bbox([[.5,.5]]*21))
        self.assertIsNone(g.hand_bbox([[float('nan'),.5]]*21))

    def test_missing_hand_points_use_aux_compatible_drawing_sentinel(self):
        adapter=g.OpenPose.__new__(g.OpenPose)
        metadata={'target_hand':keypoints()[:13]+[None]*8,'target_hand_method':'openpose_hand_on_guided_crop'}
        adapter.detect=lambda image,guide:([],metadata)
        seen=[]
        def draw(canvas,points):
            seen.extend(points);self.assertTrue(all(p is not None for p in points));return canvas
        fake=SimpleNamespace(draw_poses=lambda *a,**k:np.zeros((20,20,3),dtype='uint8'),util=SimpleNamespace(draw_handpose=draw))
        with patch.dict(sys.modules,{'controlnet_aux':SimpleNamespace(),'controlnet_aux.open_pose':fake,
            'controlnet_aux.open_pose.body':SimpleNamespace(Keypoint=namedtuple('K','x y'))}):
            image,_=adapter.control(Image.new('RGB',(20,20)),[0,0,1,1])
        self.assertEqual(image.size,(20,20));self.assertEqual(seen[-1].x,-1)

    def test_no_generation_for_body_only_pose(self):
        adapter=g.OpenPose.__new__(g.OpenPose)
        adapter.detect=lambda image,guide:([],{'target_hand':None})
        fake=SimpleNamespace(draw_poses=None,util=None)
        with patch.dict(sys.modules,{'controlnet_aux':SimpleNamespace(),'controlnet_aux.open_pose':fake,
            'controlnet_aux.open_pose.body':SimpleNamespace(Keypoint=None)}):
            with self.assertRaisesRegex(ValueError,'body-only'):adapter.control(Image.new('RGB',(20,20)),[0,0,1,1])

    def test_receipt_contains_actual_prompts_proposals_but_no_ground_truth(self):
        plan=self.prepare();job=plan['jobs'][0];backend=FakeBackend()
        receipt=g.generate_job(self.output,job,plan['config'],sha256(self.output/'plan.json'),backend)
        self.assertEqual(receipt['prompt'],job['prompt']);self.assertEqual(receipt['seed'],job['seed'])
        self.assertEqual(receipt['labels'],[]);self.assertEqual(receipt['bboxes'],[])
        self.assertEqual(receipt['annotation_status'],'needs_review')
        self.assertEqual(receipt['bbox_candidates'][0]['bbox'],[.6,.6,.1,.1])
        self.assertNotEqual(receipt['bbox_candidates'][0]['bbox'],job['source_bbox_xywh'])
        self.assertEqual(len(receipt['artifact_sha256']),4)

    def test_resume_skips_only_committed_verified_images(self):
        plan=self.prepare();job=plan['jobs'][0];backend=FakeBackend();digest=sha256(self.output/'plan.json')
        first=g.generate_job(self.output,job,plan['config'],digest,backend)
        self.assertEqual(g.generate_job(self.output,job,plan['config'],digest,backend),first)
        self.assertEqual(backend.calls,1)
        self.assertEqual(len(list((self.output/'records').glob('*.json'))),1)
        (self.output/job['image']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'artifact changed'):g.generate_job(self.output,job,plan['config'],digest,backend)
        self.assertEqual(backend.calls,1)

    def test_interrupted_uncommitted_image_is_regenerated(self):
        plan=self.prepare();job=plan['jobs'][0];path=self.output/job['image'];path.parent.mkdir(parents=True)
        path.write_bytes(b'incomplete');backend=FakeBackend()
        g.generate_job(self.output,job,plan['config'],sha256(self.output/'plan.json'),backend)
        self.assertEqual(backend.calls,1)
        with Image.open(path) as image:self.assertEqual(image.size,(512,512))

    def test_incomplete_receipt_cannot_skip_generation(self):
        plan=self.prepare();job=plan['jobs'][0];path=self.output/job['receipt'];path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'status':'generated','source_id':job['source_id'],
                                   'plan_sha256':sha256(self.output/'plan.json'),'artifact_sha256':{}}))
        with self.assertRaisesRegex(ValueError,'Incomplete'):g.completed_receipt(self.output,job,sha256(self.output/'plan.json'))

    def test_generated_proposals_are_recomputed_on_output_pixels(self):
        adapter=g.OpenPose.__new__(g.OpenPose);calls=[];measured=keypoints(.7,.6)
        def detect(image,guide):
            calls.append(guide);return [],{'hands':[measured]}
        adapter.detect=detect
        proposals,_=adapter.proposals(Image.new('RGB',(512,512)),{'target_hand':keypoints()})
        self.assertEqual(proposals[0]['bbox'],g.hand_bbox(measured))
        self.assertNotEqual(proposals[0]['bbox'],calls[0])
        self.assertIsNone(proposals[0]['label'])

    def test_run_without_cuda_never_constructs_model_backend(self):
        self.prepare()
        with patch.object(g,'require_cuda',side_effect=ValueError('CUDA required')),patch.object(g,'Backend') as backend:
            with self.assertRaisesRegex(ValueError,'CUDA'):g.run(self.output,4)
            backend.assert_not_called()
        self.assertFalse((self.output/'environment.json').exists())

    def test_cuda_guard_checks_before_model_imports(self):
        fake=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
        with patch.dict(sys.modules,{'torch':fake}):
            with self.assertRaisesRegex(ValueError,'No models'):g.require_cuda()

    def test_completed_smoke_prefix_can_be_inspected_without_cuda(self):
        plan=self.prepare();backend=FakeBackend();digest=sha256(self.output/'plan.json')
        for job in plan['jobs'][:4]:g.generate_job(self.output,job,plan['config'],digest,backend)
        with patch.object(g,'require_cuda',side_effect=AssertionError('CUDA touched')):
            result=g.run(self.output,4)
        self.assertEqual(result['generated'],4)
        self.assertEqual(result['generated_by_class'],{c:1 for c in CLASSES})
        self.assertEqual(result['human_approved'],0)

    def test_gpu_versions_are_pinned_to_commits(self):
        for model in g.MODELS.values():self.assertRegex(model['revision'],r'^[0-9a-f]{40}$')

    def test_backend_uses_pinned_sd15_controlnet_and_low_memory_api(self):
        plan=self.prepare();pipe=Mock();pipe.scheduler.config={};pipe.safety_checker=object()
        control=Mock();pipeline=Mock();pipeline.from_pretrained.return_value=pipe
        scheduler=Mock();loader=Mock();loader.from_pretrained.return_value=control
        fake=SimpleNamespace(ControlNetModel=loader,StableDiffusionControlNetPipeline=pipeline,DDIMScheduler=scheduler)
        torch=SimpleNamespace(float16='fp16',float32='fp32')
        with patch.dict(sys.modules,{'diffusers':fake}),patch.object(g,'OpenPose',return_value=FakePose()):
            backend=g.Backend(plan['config'],torch)
        self.assertIs(backend.pipe,pipe)
        self.assertEqual(loader.from_pretrained.call_args.kwargs['revision'],g.MODELS['controlnet']['revision'])
        self.assertEqual(pipeline.from_pretrained.call_args.kwargs['revision'],g.MODELS['base']['revision'])
        self.assertEqual(pipeline.from_pretrained.call_args.kwargs['torch_dtype'],'fp16')
        pipe.enable_sequential_cpu_offload.assert_called_once();pipe.enable_model_cpu_offload.assert_not_called()
        pipe.enable_attention_slicing.assert_not_called();pipe.to.assert_not_called()

    def test_blocked_pose_is_not_counted_and_does_not_stop_other_classes(self):
        self.prepare();backend=FakeBackend();original=backend.pose.control;calls=[]
        def sometimes(image,guide):
            calls.append(guide)
            if len(calls)==1:raise g.PoseNotFound('no usable target hand')
            return original(image,guide)
        backend.pose.control=sometimes
        torch=SimpleNamespace(set_num_threads=lambda n:None,backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True)))
        with patch.object(g,'require_cuda',return_value=torch),patch.object(g,'environment',return_value={'purpose':'unit_test'}),\
             patch.object(g,'Backend',return_value=backend),patch('builtins.print'):
            result=g.run(self.output,4)
        self.assertEqual(result['generated'],3);self.assertEqual(result['blocked_pose'],1)
        with patch.object(g,'require_cuda',side_effect=AssertionError('unexpected model work')):
            self.assertEqual(g.run(self.output,4),result)

    def test_model_failure_leaves_retryable_receipt_without_claiming_an_image(self):
        self.prepare();backend=FakeBackend();backend.generate=Mock(side_effect=RuntimeError('simulated OOM'))
        torch=SimpleNamespace(set_num_threads=lambda n:None,backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True)))
        with patch.object(g,'require_cuda',return_value=torch),patch.object(g,'environment',return_value={'purpose':'unit_test'}),\
             patch.object(g,'Backend',return_value=backend):
            with self.assertRaisesRegex(RuntimeError,'simulated OOM'):g.run(self.output,4)
        result=g.status(self.output);self.assertEqual(result['generated'],0);self.assertEqual(result['failed'],1)


if __name__ == '__main__':unittest.main()
