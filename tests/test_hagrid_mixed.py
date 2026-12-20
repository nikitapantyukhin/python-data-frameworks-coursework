"""Mixed release safety: archives, review gates, exact quotas and group leakage."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import stat
import json
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen
import zipfile

from scripts.common import CLASSES, ROOT
from scripts.hagrid import mixed as m
from scripts.hagrid import train
from scripts.common import sha256, write_json
from tests.test_hagrid_protocol import real


class ArchiveSafetyTests(unittest.TestCase):
    def test_traversal_absolute_backslash_and_symlinks_are_rejected_before_writes(self):
        for name in ('../escape.jpg', '/absolute.jpg', 'C:/image.jpg', 'images\\bad.jpg'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                entry = zipfile.ZipInfo('member')
                entry.filename = name  # Preserve raw separators on Windows as well.
                with zipfile.ZipFile(root / 'input.zip', 'w') as archive: archive.writestr(entry, b'image')
                with self.assertRaises(ValueError): m.safe_unzip(root / 'input.zip', root / 'out')
                self.assertFalse((root / 'out').exists())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); entry = zipfile.ZipInfo('link')
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(root / 'input.zip', 'w') as archive: archive.writestr(entry, '../elsewhere')
            with self.assertRaises(ValueError): m.safe_unzip(root / 'input.zip', root / 'out')

    def test_crc_checked_and_existing_extraction_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / 'input.zip', 'w') as archive: archive.writestr('images/a.jpg', b'bytes')
            before = (root / 'input.zip').read_bytes()
            m.safe_unzip(root / 'input.zip', root / 'out')
            self.assertEqual((root / 'out/images/a.jpg').read_bytes(), b'bytes')
            self.assertEqual((root / 'input.zip').read_bytes(), before)
            with self.assertRaises(ValueError): m.safe_unzip(root / 'input.zip', root / 'out')


class HumanReviewTests(unittest.TestCase):
    def review(self):
        return dict(status='accepted', reviewer='human', review_kind='human_visual',
                    reviewed_at='2026-12-19T15:00:00+00:00', image_sha256='hash:a',
                    labels=['like'], bboxes=[[.1, .2, .3, .4]], **{k: True for k in m.REVIEW_FLAGS})

    def test_automatic_labels_missing_checks_wrong_hash_and_invalid_boxes_fail(self):
        row = real()
        self.assertTrue(m.validate_review(row, self.review()))
        for field, value in [('review_kind', 'automatic_unconfirmed'), ('bbox_reviewed', False),
                             ('image_sha256', 'other'), ('reviewer', ''), ('labels', ['fist']),
                             ('bboxes', [[.9, .1, .3, .2]]), ('bboxes', [[0, 0, float('nan'), .3]])]:
            with self.subTest(field=field, value=value):
                review = self.review(); review[field] = value
                with self.assertRaises(ValueError): m.validate_review(row, review)

    def test_rejection_does_not_require_made_up_boxes(self):
        review = self.review(); review.update(status='rejected', bboxes=[], labels=[])
        for k in m.REVIEW_FLAGS: review[k] = False
        self.assertTrue(m.validate_review(real(), review))

    def test_training_gate_cannot_use_preview(self):
        with patch.object(m, 'check', return_value={'training_ready': False}):
            with self.assertRaisesRegex(ValueError, 'blocked'): m.require_ready('preview')


class ReviewServerTests(unittest.TestCase):
    def test_idle_browser_preconnection_does_not_block_queue(self):
        original = m.ThreadingHTTPServer
        ready = threading.Event()
        state = {}
        def factory(address, handler):
            server = original(address, handler)
            state['server'] = server; ready.set()
            return server
        with tempfile.TemporaryDirectory() as folder, patch.object(m, 'checked_import', return_value=[]), patch.object(m, 'ThreadingHTTPServer', side_effect=factory):
            worker = threading.Thread(target=m.review_server, args=(Path(folder), 0), daemon=True)
            worker.start(); self.assertTrue(ready.wait(5))
            server = state['server']
            address = server.server_address
            idle = socket.create_connection(address, timeout=1)
            try:
                with urlopen(f'http://127.0.0.1:{address[1]}/queue', timeout=2) as response:
                    self.assertEqual(json.load(response), [])
                with urlopen(f'http://127.0.0.1:{address[1]}/', timeout=2) as response:
                    self.assertIn('Подтверждаю все 5', response.read().decode())
            finally:
                idle.close(); server.shutdown(); server.server_close(); worker.join(3)


class FinalPriorityTests(unittest.TestCase):
    def test_test_gate_requires_all_finals_but_can_precede_frozen_cv_jobs(self):
        manifest = dict(configuration_sha256='cfg', configuration={'epochs': 40}, jobs=[
            {'name': f'{v}_final', 'variant': v, 'fold': None} for v in 'ABCDE'] +
            [{'name': 'A_cv1', 'variant': 'A', 'fold': 1}])
        with tempfile.TemporaryDirectory() as folder, patch.object(train, 'checked_series', return_value=manifest):
            output = Path(folder)
            for v in 'ABCDE':
                run = output / f'{v}_final'; run.mkdir()
                (run / 'last.pt').write_bytes(b'test-checkpoint')
                write_json(run / 'history.json', dict(status='completed', epochs=list(range(40))))
                write_json(run / 'training.json', dict(status='completed', variant=v, fold=None,
                    configuration_sha256='cfg', checkpoint='last.pt', checkpoint_sha256=sha256(run / 'last.pt'),
                    history_sha256=sha256(run / 'history.json')))
            self.assertEqual(train.completed(output, finals_only=True), manifest)
            with self.assertRaises(FileNotFoundError): train.completed(output)
            (output / 'E_final/last.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint'): train.completed(output, finals_only=True)


class MixedQuotaTests(unittest.TestCase):
    def pool(self):
        return [dict(source_id=f'{c}:{method}:{i}', label=c, method=method)
                for c in CLASSES for method in ('geometric', 'photometric') for i in range(510)]

    def test_all_accepted_generations_enter_and_control_is_balanced_reproducible(self):
        pool = self.pool()
        gen = [dict(source_id=f'g:{c}:{i}', label=c, method='generative') for c in CLASSES for i in range(201)]
        selected, quotas = m.select_mixed(pool, gen)
        self.assertEqual(len(selected), 4000)
        self.assertEqual(Counter(r['label'] for r in selected), {c: 1000 for c in CLASSES})
        self.assertTrue({r['source_id'] for r in gen} <= {r['source_id'] for r in selected})
        self.assertTrue(all(abs(q['geometric'] - q['photometric']) <= 1 for q in quotas.values()))
        self.assertEqual(m.select_mixed(list(reversed(pool)), list(reversed(gen))), (selected, quotas))
        control = m.control_rows(selected)
        self.assertEqual(len(control), 200)
        self.assertEqual(Counter(r['label'] for r in control), {c: 50 for c in CLASSES})
        self.assertEqual(control, m.control_rows(list(reversed(selected))))
        self.assertNotEqual(control, m.control_rows(selected, seed=8))

    def test_asymmetric_existing_methods_fill_as_evenly_as_available_and_shortfall_blocks(self):
        pool = [r for r in self.pool() if not (r['label'] == 'like' and r['method'] == 'geometric' and int(r['source_id'].split(':')[-1]) >= 487)]
        # 487 + 510 cannot reach 1000; no silent padding or image duplication.
        with self.assertRaisesRegex(ValueError, 'accept at least 3'): m.select_mixed(pool, [])
        pool += [dict(source_id=f'like:photometric:{i}', label='like', method='photometric') for i in range(510, 520)]
        _, quotas = m.select_mixed(pool, [])
        self.assertEqual(quotas['like'], dict(generative=0, geometric=487, photometric=513, missing=0))

    def test_preview_explicit_shortfall_and_exact_ready_selection(self):
        pool = [r for r in self.pool() if not (r['label'] == 'like' and r['method'] == 'geometric' and int(r['source_id'].split(':')[-1]) >= 487)]
        selected, quotas = m.select_mixed(pool, [], allow_shortfall=True)
        self.assertEqual(quotas['like']['missing'], 3)
        self.assertEqual(len(selected), 3997)
        gen = [dict(source_id=f'like:generated:{i}', label='like', method='generative') for i in range(3)]
        selected, quotas = m.select_mixed(pool, gen)
        self.assertEqual(len(selected), 4000)
        self.assertEqual(quotas['like']['missing'], 0)


class MixedScopeTests(unittest.TestCase):
    def test_cv_inherits_canonical_assignment_and_excludes_all_held_out_children(self):
        parents = [real(f'{c}{i}', group=f'{c}{i}', label=c) for c in CLASSES for i in range(2)]
        manual = [dict(real(f'm{i}', group=f'm{i}', label=CLASSES[i % 4]), source='manual') for i in range(200)]
        children = [dict(deepcopy(p), source='synthetic', source_id=f'{p["source_id"]}:g:{i}',
                         parent_source_id=p['source_id'], method='generative') for p in parents for i in range(60)]
        holdout = real('test', group='test', split='test')
        catalog = parents + manual + children + [holdout]
        final = dict(seed=7, variants={'A': [r['source_id'] for r in parents]}, evaluation=['test'], excluded_holdout=[], validation=[])
        fold = dict(seed=8, fold=1, variants={'A': [r['source_id'] for r in parents[1:]]},
                    evaluation=[parents[0]['source_id']], excluded_holdout=['test'])
        _, folds = m.scopes_for(catalog, {'final': final, 'cv': [fold]})
        scope = folds[0]
        selected = set(scope['variants']['D'])
        self.assertFalse(selected & {r['source_id'] for r in children if r['parent_source_id'] == parents[0]['source_id']})
        self.assertEqual(scope['evaluation'], fold['evaluation'])
        self.assertEqual(Counter(r['label'] for r in m.control_rows([r for r in children if r['parent_source_id'] != parents[0]['source_id']], seed=8)), {c: 50 for c in CLASSES})
        broken = deepcopy(scope); broken['variants']['C'].append(children[0]['source_id'])
        with self.assertRaises(ValueError): m.audit_scope(catalog, broken)


class PseudoLabelTests(unittest.TestCase):
    def test_cv_uses_classical_supplements_without_global_teacher_pseudolabels(self):
        parents=[real(f'{c}{i}',group=f'{c}{i}',label=c) for c in CLASSES for i in range(2)]
        manual=[dict(real(f'm{i}',group=f'm{i}',label=CLASSES[i%4]),source='manual') for i in range(200)]
        children=[dict(deepcopy(p),source='synthetic',source_id=f'{p["source_id"]}:{method}:{i}',
                       parent_source_id=p['source_id'],method=method,
                       annotation_status='pseudo_labeled' if method=='generative' else 'transformed_original')
                  for p in parents for method in ('geometric','generative') for i in range(60)]
        test=real('test',group='test',split='test')
        final=dict(seed=7,variants={'A':[r['source_id'] for r in parents]},evaluation=['test'],excluded_holdout=[],validation=[])
        fold=dict(seed=8,fold=1,variants={'A':[r['source_id'] for r in parents[1:]]},evaluation=[parents[0]['source_id']],excluded_holdout=['test'])
        catalog=parents+manual+children+[test]
        main,cv=m.scopes_for(catalog,dict(final=final,cv=[fold]))
        generated={r['source_id'] for r in children if r['method']=='generative'}
        self.assertTrue(generated<=set(main['variants']['C']))
        self.assertFalse(generated & {sid for ids in cv[0]['variants'].values() for sid in ids})
        self.assertEqual(cv[0]['pseudo_label_policy'],'conventional_only_teacher_independent_CV')
        self.assertEqual(len(cv[0]['variants']['E'])-len(cv[0]['variants']['A']),200)

    def candidate(self):
        return dict(real(), parent_source_id='parent')

    def proposal(self):
        return dict(source_id='a', image_sha256='hash:a', expected_class='like', parent_source_id='parent',
                    labels=['like'], predicted_classes=['like'], bboxes=[[.1,.2,.3,.4]],
                    xyxyn=[[.1,.2,.4,.6]], confidence=[.8], checkpoint_sha256='model')

    def test_strict_filter_rejects_bad_boxes_classes_and_any_weak_detection_without_dropping_boxes(self):
        self.assertEqual(m.pseudo_qc(self.candidate(), self.proposal(), .5), [])
        for field, value, reason in [('confidence', [.49], 'low_or_invalid_confidence'),
                                     ('predicted_classes', ['palm'], 'class_disagreement'),
                                     ('bboxes', [[.9,.2,.3,.4]], 'invalid_geometry'),
                                     ('xyxyn', [[.1,.2,.2,.3]], 'invalid_geometry'),
                                     ('image_sha256', 'other', 'image_hash_mismatch')]:
            proposal = self.proposal(); proposal[field] = value
            self.assertIn(reason, m.pseudo_qc(self.candidate(), proposal, .5))
        proposal = self.proposal()
        for field in ('labels','predicted_classes','bboxes','xyxyn'):
            proposal[field] += deepcopy(proposal[field])
        proposal['confidence'] = [.95,.1]
        self.assertIn('low_or_invalid_confidence', m.pseudo_qc(self.candidate(), proposal, .5))

    def test_authorized_nearest_available_targets_preserve_4000_without_quota_padding(self):
        pool = [dict(label=c, source_id=f'{c}:{i}', method='geometric' if i%2 else 'photometric')
                for c,n in [('like',996),('dislike',1010),('palm',966),('fist',1028)] for i in range(n)]
        generated = [dict(label=c, source_id=f'p:{c}:{i}', method='generative')
                     for c,n in [('like',7),('dislike',9),('palm',17),('fist',9)] for i in range(n)]
        targets = m.nearest_class_targets(pool, generated)
        self.assertEqual(targets, dict(like=1003,dislike=1007,palm=983,fist=1007))
        self.assertEqual(targets, m.nearest_class_targets(list(reversed(pool)), list(reversed(generated))))
        selected, quotas = m.select_mixed(pool,generated,class_targets=targets)
        self.assertEqual(len(selected),4000)
        self.assertEqual(Counter(r['label'] for r in selected), targets)
        self.assertTrue(all(q['missing']==0 for q in quotas.values()))
        self.assertEqual(m.nearest_class_targets(pool,[]),dict(like=996,dislike=1010,palm=966,fist=1028))

    def test_pseudo_annotations_remain_automatic_after_assistant_or_human_visual_screen(self):
        row, proposal = self.candidate(), self.proposal()
        screen = dict(threshold=.5,checkpoint_sha256='model')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder); write_json(path/'selection.json', screen)
            snapshot = [dict(source_id='a',excluded=False,visually_reviewed=True,reviewer='assistant',
                             reviewer_kind='assistant',assistant_visual_reviewed=True,human_visual_reviewed=False,
                             recorded_at='2026-12-19T15:00:00+00:00')]
            with patch.object(m,'checked_selection',return_value=(screen,{'a':row},[dict(source_id='a',proposal=proposal)])):
                result = m.pseudo_generated(path,snapshot)[0]
                self.assertEqual(result['annotation_status'],'pseudo_labeled')
                self.assertFalse(result['annotation_provenance']['human_bbox_annotation'])
                self.assertEqual(result['bboxes'],proposal['bboxes'])
                self.assertEqual(result['confidence'],proposal['confidence'])
                self.assertFalse(result['visual_review']['human_visual_reviewed'])
                snapshot[0]['excluded']=True
                self.assertEqual(m.pseudo_generated(path,snapshot),[])

    def test_id_exclusions_do_not_invent_visual_review_and_actor_history_remains_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            write_json(path/'contacts.json',[dict(number=1,source_id='a',candidate_id='candidate')])
            m.append_visual(path,['candidate'],'exclude','operator')
            row=m.visual_decisions(path)['a']
            self.assertFalse(row['visually_reviewed']); self.assertTrue(row['excluded'])
            m.append_visual(path,['001'],'viewed','assistant',True,reviewer_kind='assistant')
            row=m.visual_decisions(path)['a']
            self.assertTrue(row['assistant_visual_reviewed']); self.assertFalse(row['human_visual_reviewed'])
            self.assertTrue(row['excluded'])
            m.append_visual(path,['a'],'retain','human',True,reviewer_kind='human')
            row=m.visual_decisions(path)['a']
            self.assertTrue(row['human_visual_reviewed']); self.assertTrue(row['assistant_visual_reviewed'])
            self.assertFalse(row['excluded'])

    def test_new_visual_exclusions_block_training_on_an_obsolete_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            write_json(path/'plan.json',dict(data_version=m.PSEUDO_VERSION,pseudo_selection=str(path)))
            from scripts.common import write_jsonl
            write_jsonl(path/'pseudo_visual_snapshot.jsonl',[])
            with patch.object(m,'check',return_value={'training_ready':True}), patch.object(m,'visual_decisions',return_value={'a':{'excluded':True}}):
                with self.assertRaisesRegex(ValueError,'exclusions changed'):m.require_ready(path)

    def test_stale_page_view_cannot_undo_concurrent_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            write_json(path/'contacts.json',[dict(number=1,source_id='a',candidate_id='candidate')])
            m.append_visual(path,['1'],'exclude','assistant',True,reviewer_kind='assistant',notes='Incomplete BBox')
            # Simulate a page view written from a state read before the exclusion.
            with (path/'visual_decisions.jsonl').open('a') as out:
                out.write(json.dumps(dict(source_id='a',action='viewed',excluded=False,visually_reviewed=True,
                                          reviewer='human',reviewer_kind='human',recorded_at='2026-12-19T15:00:00+00:00'))+'\n')
            result=m.visual_decisions(path)['a']
            self.assertTrue(result['excluded'])
            self.assertEqual(result['exclusion_reason'],'Incomplete BBox')
            self.assertTrue(result['assistant_visual_reviewed']); self.assertTrue(result['human_visual_reviewed'])
            m.append_visual(path,['1'],'retain','human',True,reviewer_kind='human')
            self.assertFalse(m.visual_decisions(path)['a']['excluded'])


class FExtensionTests(unittest.TestCase):
    def release(self):
        parents = [real(f'{c}{i}', group=f'{c}{i}', label=c) for c in CLASSES for i in range(2)]
        manual = [dict(real(f'm{i}', group=f'm{i}', label=CLASSES[i % 4]), source='manual') for i in range(200)]
        children = [dict(deepcopy(p), source='synthetic', source_id=f'{p["source_id"]}:{method}:{i}',
                         parent_source_id=p['source_id'], method=method,
                         annotation_status='pseudo_labeled' if method == 'generative' else 'transformed_original')
                    for p in parents for method in ('geometric', 'generative') for i in range(60)]
        holdout = real('test', group='test', split='test')
        catalog = parents + manual + children + [holdout]
        final = dict(seed=7, variants={'A':[r['source_id'] for r in parents]},
                     evaluation=['test'], excluded_holdout=[], validation=[])
        folds = [dict(seed=7+i, fold=i, variants={'A':[r['source_id'] for r in parents[1:]]},
                      evaluation=[parents[0]['source_id']], excluded_holdout=['test']) for i in range(1,6)]
        main, cv = m.scopes_for(catalog, dict(final=final, cv=folds))
        return catalog, dict(final=main, cv=cv, training_ready=True,
            data_version=m.PSEUDO_VERSION, cv_protocol='conventional_only_control')

    def test_exact_B_E_reuse_preserves_all_original_scopes_and_input(self):
        catalog, plan = self.release(); before = deepcopy(plan)
        extended = m.extend_f_plan(catalog, plan, {'initial_state_sha256':'initial'})
        self.assertEqual(plan, before)
        for old, new in zip([plan['final'], *plan['cv']], [extended['final'], *extended['cv']]):
            real_ids = set(old['variants']['A'])
            supplement = [s for s in old['variants']['E'] if s not in real_ids]
            self.assertEqual(new['variants']['F'], old['variants']['B'] + supplement)
            self.assertEqual(len(new['variants']['F']), len(real_ids) + 400)
            restored = deepcopy(new)
            del restored['variants']['F']; del restored['statistics']['F']
            restored['audit'] = dict(restored['audit'], checked_variants=5)
            self.assertEqual(restored, old)
        self.assertEqual(extended['training_variants'], ['F'])

    def test_resampled_reordered_or_missing_manual_F_fails(self):
        catalog, plan = self.release(); scope = m.extend_f_plan(catalog, plan, {})['final']
        for ids in [scope['variants']['F'][::-1], scope['variants']['E'], scope['variants']['B']]:
            broken = deepcopy(scope); broken['variants']['F'] = ids
            with self.assertRaisesRegex(ValueError, 'F must reuse'): m.audit_scope(catalog, broken)

    def test_F_cv_excludes_pseudo_teacher_and_held_out_descendants(self):
        catalog, plan = self.release(); extended = m.extend_f_plan(catalog, plan, {})
        by = {r['source_id']:r for r in catalog}
        for scope in extended['cv']:
            train_ids = scope['variants']['F']
            self.assertTrue(all(by[s].get('method') != 'generative' for s in train_ids))
            blocked = set(scope['evaluation'] + scope['excluded_holdout'])
            self.assertFalse(set(train_ids) & blocked)
            self.assertTrue(all(by[s].get('parent_source_id') not in blocked for s in train_ids))
            self.assertTrue(m.audit_scope(catalog, scope)['passed'])
        broken = deepcopy(extended['cv'][0])
        broken['variants']['F'][-1] = 'like0:generative:0'
        with self.assertRaises(ValueError): m.audit_scope(catalog, broken)

    def test_series_contains_exactly_six_F_jobs_with_the_same_configuration(self):
        catalog, plan = self.release(); plan = m.extend_f_plan(catalog, plan, {'initial_state_sha256':'initial'})
        with tempfile.TemporaryDirectory() as folder, patch.object(train, 'run_data', return_value=(catalog, plan)), \
                patch.object(train, 'data_identity', return_value={}), patch.object(train, 'require_ready_data'):
            manifest = train.prepare_series(Path(folder)/'runs', Path(folder)/'data')
            self.assertEqual(manifest['configuration'], train.configuration())
            self.assertEqual([j['name'] for j in manifest['jobs']], ['F_final', *[f'F_cv{i}' for i in range(1,6)]])
            self.assertEqual(m.read(Path(folder)/'runs/initial_final.json')['initial_state_sha256'], 'initial')
            with self.assertRaisesRegex(ValueError, 'only F'):
                train.prepare_series(Path(folder)/'other', Path(folder)/'data', variants=['A'])

    def test_dry_run_and_phase_selection_never_launch_A_E(self):
        manifest = dict(data_dir='/data', configuration=train.configuration(), jobs=[
            dict(variant='F',fold=f,name=f'F_cv{f}' if f else 'F_final') for f in [None,1,2,3,4,5]])
        with tempfile.TemporaryDirectory() as folder, patch.object(m,'local_path',return_value=Path(folder)), \
                patch.object(m,'require_ready'), patch.object(train,'checked_series',return_value=manifest), \
                patch.object(train,'completed') as completed, patch('subprocess.run') as process, \
                patch.object(m,'relative',return_value='series'):
            write_json(Path(folder)/'series.json',manifest)
            result = m.run_jobs('/data',folder,phase='cv',variants=['F'],dry_run=True)
            self.assertEqual(len(result['jobs']),5); process.assert_not_called(); completed.assert_not_called()
            m.run_jobs('/data',folder,phase='final',variants=['F'])
            self.assertEqual(process.call_count,1)
            self.assertIn('F',process.call_args.args[0]); self.assertNotIn('--fold',process.call_args.args[0])
            process.reset_mock()
            m.run_jobs('/data',folder,phase='cv',variants=['F'])
            self.assertEqual(process.call_count,5)
            self.assertEqual([call.args[0][-1] for call in process.call_args_list],list('12345'))
            with self.assertRaisesRegex(ValueError,'selected variants'):
                m.run_jobs('/data',folder,variants=['A'],dry_run=True)

    def test_F_bootstrap_has_one_column_and_no_invented_comparisons(self):
        import numpy as np
        from scripts.hagrid import evaluate
        from scripts.metrics import paired_intervals
        with patch.object(evaluate,'resampled_ap',side_effect=lambda groups, ids: np.array([len(set(ids))])):
            first = evaluate.bootstrap_selected_ap({'F':{'g1':None,'g2':None}},repeats=8,seed=42)
            second = evaluate.bootstrap_selected_ap({'F':{'g1':None,'g2':None}},repeats=8,seed=42)
        self.assertEqual(first[2].shape,(8,1))
        np.testing.assert_array_equal(first[1],second[1]); np.testing.assert_array_equal(first[2],second[2])
        self.assertTrue(paired_intervals(first[2],{'F':.5}).empty)
        with patch.object(evaluate,'bootstrap_ap',return_value='legacy') as legacy:
            self.assertEqual(evaluate.bootstrap_selected_ap(dict.fromkeys('ABCDE')), 'legacy')
            legacy.assert_called_once()

    def test_F_readiness_uses_the_immutable_source_visual_snapshot(self):
        plan = dict(data_version=m.PSEUDO_VERSION, pseudo_selection='selection', f_extension={'data':'source'})
        with patch.object(m,'check',return_value={'training_ready':True}), patch.object(m,'read',return_value=plan), \
                patch.object(m,'visual_decisions',return_value={'a':{'excluded':True}}), \
                patch.object(m,'read_jsonl',return_value=[{'source_id':'a','excluded':True}]) as snapshot:
            self.assertEqual(m.require_ready('extension'),plan)
            snapshot.assert_called_once_with(m.ROOT/'source/pseudo_visual_snapshot.jsonl')
        with patch.object(m,'check',return_value={'training_ready':True}), patch.object(m,'read',return_value=plan), \
                patch.object(m,'visual_decisions',return_value={'a':{'excluded':True}}), patch.object(m,'read_jsonl',return_value=[]):
            with self.assertRaisesRegex(ValueError,'exclusions changed'):m.require_ready('extension')

    def test_F_analysis_collects_its_final_and_five_folds_without_A_E_files(self):
        import numpy as np
        import pandas as pd
        from scripts.hagrid import evaluate
        jobs = [dict(variant='F',fold=f,name=f'F_cv{f}' if f else 'F_final') for f in [None,1,2,3,4,5]]
        manifest = dict(configuration=train.configuration(), jobs=jobs, data_version=m.PSEUDO_VERSION)
        epoch = dict(class_ap=np.full((4,10),.5).tolist(), epoch=1, optimizer_updates=1,
                     processed_examples=1, train_seconds=1., validation_seconds=.1, loss={}, metrics={})
        history = dict(epochs=[epoch], process_seconds=2., peak_ram_bytes=1, peak_vram_bytes=0)
        with tempfile.TemporaryDirectory() as folder, patch.object(train,'completed',return_value=manifest), \
                patch.object(evaluate,'load_ap_groups',return_value={'g':None}), \
                patch.object(evaluate,'ap_from_statistics',return_value=(np.arange(4),np.full((4,10),.5))), \
                patch.object(evaluate,'bootstrap_selected_ap',return_value=(['g'],np.zeros((2,1)),np.array([[.4],[.6]]))):
            path = Path(folder)
            for job in jobs:write_json(path/job['name']/'history.json',history)
            write_json(path/'test/evaluation_receipt.json',{'all_training_completed_before_test':True})
            write_json(path/'test/metrics.json',{'clean':{'F':{'variant':'F','map50_95':.5,'map50':.5}}})
            analysis = evaluate.analyse_run(path,repeats=2)
            self.assertEqual(pd.read_csv(analysis/'final_validation.csv').variant.tolist(),['F'])
            self.assertEqual(pd.read_csv(analysis/'cv_runs.csv').fold.tolist(),list(range(1,6)))
            self.assertEqual(pd.read_csv(analysis/'bootstrap_replicates.csv').columns.tolist(),['F'])
            self.assertTrue(pd.read_csv(analysis/'bootstrap_intervals.csv').empty)


class ResultProcessingTests(unittest.TestCase):
    """Small result fixtures; no training, dataset mutation or model loading."""

    def test_six_models_share_bootstrap_draws_and_reject_unpaired_groups(self):
        import numpy as np
        from scripts.hagrid import evaluate
        models = {v: {'g1': .1, 'g2': .8} for v in 'ABCDEF'}
        def score(model, keys): return np.array([np.mean([model[k] for k in keys])])
        with patch.object(evaluate, 'resampled_ap', side_effect=score):
            keys, draws, scores = evaluate.bootstrap_selected_ap(models, repeats=20, seed=7)
            self.assertEqual(scores.shape, (20, 6))
            for i in range(1,6): np.testing.assert_array_equal(scores[:,0], scores[:,i])
            self.assertEqual(draws.shape, (20,2))
            models['F'] = {'different': .2}
            with self.assertRaisesRegex(ValueError, 'Unpaired'): evaluate.bootstrap_selected_ap(models, 2)

    def test_trained_tar_rejects_traversal_links_duplicates_and_no_overwrite(self):
        import io, tarfile
        with tempfile.TemporaryDirectory() as temporary, patch.object(m,'local_path',side_effect=Path), patch.object(m,'relative',side_effect=str):
            root=Path(temporary);data=root/'data';data.mkdir()
            write_json(data/'plan.json',{'training_variants':['F']})
            for bad in ['../escape','/absolute','C:/bad','link','duplicate']:
                archive=root/'input.tar'
                with tarfile.open(archive,'w') as tar:
                    item=tarfile.TarInfo(bad)
                    if bad=='link': item.type=tarfile.SYMTYPE;item.linkname='../outside';tar.addfile(item)
                    elif bad=='duplicate': tar.addfile(item);tar.addfile(item)
                    else: tar.addfile(item,io.BytesIO())
                with self.assertRaises(ValueError): m.import_trained_f(archive,root/'out',data)
                self.assertFalse((root/'out').exists())
            (root/'out').mkdir()
            with self.assertRaisesRegex(ValueError,'exists'): m.import_trained_f(root/'missing.tar',root/'out',data)

    def test_isolated_f_collector_has_no_invented_baseline_or_historical_cost_flag(self):
        import numpy as np
        import pandas as pd
        from scripts.compare import collect
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);write_json(root/'analysis.json',{'dataset':'hagrid'})
            pd.DataFrame([{'variant':'F','map50_95':.5,'fold':i} for i in range(1,6)]).to_csv(root/'cv_runs.csv',index=False)
            pd.DataFrame([{'variant':'F','map50_95':.5}]).to_csv(root/'test_models.csv',index=False)
            pd.DataFrame([{'variant':'F','fold':None,'train_seconds':3,'accounted_process_seconds':4,
                           'optimizer_updates':5,'processed_examples':10}]).to_csv(root/'computational_costs.csv',index=False)
            pd.DataFrame({'F':[.4,.5,.6]}).to_csv(root/'bootstrap_replicates.csv',index=False)
            pd.DataFrame([{'variant':'F','reconstructed_map50_95':.5}]).to_csv(root/'ap_reconstruction.csv',index=False)
            pd.DataFrame(columns=['comparison','ci95_low_pp','ci95_high_pp']).to_csv(root/'bootstrap_intervals.csv',index=False)
            pd.DataFrame([{'variant':'F','condition':'clean','map50_95':.5,'absolute_drop_pp':0,'relative_drop_percent':0}]).to_csv(root/'robustness.csv',index=False)
            tables=collect({'hagrid':root})
            self.assertTrue(np.isnan(tables['test_results'].iloc[0].gain_vs_A_pp))
            self.assertFalse(tables['computational_costs'].iloc[0].wall_is_lower_bound)

    def test_validation_does_not_read_test(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'A_final').mkdir()
            entry={'epoch':1,'class_ap':np.ones((4,10)).tolist(),'loss':{},'metrics':{},
                   'train_seconds':2,'validation_seconds':1,'optimizer_updates':3}
            write_json(root/'A_final/history.json',{'epochs':[entry],'process_seconds':4})
            with patch.object(train,'completed',return_value={'jobs':[{'variant':'A','fold':None,'name':'A_final'}]}):
                epochs,classes,costs=m.validation_results(root)
            self.assertEqual(len(classes),4);self.assertEqual(len(epochs),1)
            self.assertFalse((root/'test').exists())

    def test_completed_f_tar_import_preserves_original_and_rejects_bad_hash(self):
        import tarfile, hashlib
        from scripts.common import data_identity
        with tempfile.TemporaryDirectory() as temporary, patch.object(m,'local_path',side_effect=Path), patch.object(m,'relative',side_effect=str), patch.object(train,'require_ready_data'):
            root=Path(temporary);data=root/'data';data.mkdir();incoming=root/'gpu';incoming.mkdir()
            plan={'training_variants':['F'],'group_registry_sha256':'groups',
                  'final':{'variants':{'F':['train']},'validation':['val']},
                  'cv':[{'fold':f,'variants':{'F':[f'train{f}']},'evaluation':[f'eval{f}']} for f in range(1,6)],
                  'f_extension':{'initial_state_sha256':'initial'}}
            write_json(data/'plan.json',plan);(data/'catalog.jsonl').write_text('')
            cfg=train.configuration();digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
            jobs=[{'variant':'F','fold':f,'name':f'F_cv{f}' if f else 'F_final'} for f in [None,1,2,3,4,5]]
            manifest={'dataset':'hagrid','jobs':jobs,'configuration':cfg,'configuration_sha256':digest,
                      'data_dir':'/gpu/data','data_identity':data_identity(data),'group_registry_sha256':'groups'}
            write_json(incoming/'series.json',manifest);write_json(incoming/'initial_final.json',{'initial_state_sha256':'initial'})
            for job in jobs:
                folder=incoming/job['name'];folder.mkdir();(folder/'last.pt').write_bytes(b'tiny test fixture, no real model')
                scope=plan['final'] if job['fold'] is None else plan['cv'][job['fold']-1]
                write_json(folder/'history.json',{'status':'completed','epochs':[{'epoch':e} for e in range(1,41)],
                    'train_ids':scope['variants']['F'],
                    'evaluation_ids':scope['validation'] if job['fold'] is None else scope['evaluation'],
                    'test_used':False,'initial_state_sha256':'initial',
                    'configuration':dict(cfg['hagrid']['train'],seed=cfg['seed'],epochs=40,model=cfg['hagrid']['yaml'])})
                write_json(folder/'training.json',dict(status='completed',variant='F',fold=job['fold'],configuration_sha256=digest,
                    checkpoint='last.pt',checkpoint_sha256=sha256(folder/'last.pt'),history_sha256=sha256(folder/'history.json')))
            archive=root/'trained.tar'
            def pack():
                with tarfile.open(archive,'w') as tar:
                    tar.add(incoming,arcname='runs');tar.add(data/'plan.json',arcname='data/plan.json')
            pack();before=sha256(data/'plan.json')
            m.import_trained_f(archive,root/'imported',data)
            self.assertEqual(read_json(root/'imported/received_metadata/series.json'),manifest)
            self.assertEqual(read_json(root/'imported/series.json')['data_dir'],str(data.resolve()))
            self.assertEqual(sha256(data/'plan.json'),before)
            # A consistent new file hash must not hide membership from another fold.
            history_path=incoming/'F_cv5/history.json';original_history=history_path.read_bytes()
            history=read_json(history_path);history['train_ids']=['other-fold'];write_json(history_path,history)
            receipt_path=incoming/'F_cv5/training.json';receipt=read_json(receipt_path)
            receipt['history_sha256']=sha256(history_path);write_json(receipt_path,receipt);pack()
            with self.assertRaisesRegex(ValueError,'History Train'):m.import_trained_f(archive,root/'wrong-scope',data)
            self.assertFalse((root/'wrong-scope').exists())
            history_path.write_bytes(original_history);receipt['history_sha256']=sha256(history_path)
            write_json(receipt_path,receipt)
            (incoming/'F_cv5/last.pt').write_bytes(b'changed');pack()
            with self.assertRaisesRegex(ValueError,'hash'):m.import_trained_f(archive,root/'bad',data)
            self.assertFalse((root/'bad').exists())

    def test_imported_histories_match_final_and_all_frozen_folds(self):
        cfg=train.configuration()
        plan={'final':{'variants':{'F':['train']},'validation':['val']},
              'cv':[{'fold':f,'variants':{'F':[f'train{f}']},'evaluation':[f'eval{f}']} for f in range(1,6)],
              'f_extension':{'initial_state_sha256':'initial'}}
        for fold in [None,1,2,3,4,5]:
            scope=plan['final'] if fold is None else plan['cv'][fold-1]
            job={'variant':'F','fold':fold}
            history={'status':'completed','epochs':[{'epoch':e} for e in range(1,41)],
                'train_ids':scope['variants']['F'],
                'evaluation_ids':scope['validation'] if fold is None else scope['evaluation'],
                'test_used':False,'initial_state_sha256':'initial',
                'configuration':dict(cfg['hagrid']['train'],seed=cfg['seed'],epochs=40,model=cfg['hagrid']['yaml'])}
            train.validate_imported_history(history,job,cfg,plan)
            mutations={'train_ids':['wrong'],'evaluation_ids':['wrong'],'test_used':True,
                       'initial_state_sha256':'different',
                       'configuration':dict(history['configuration'],epochs=39),
                       'epochs':history['epochs'][:-1]}
            for key,value in mutations.items():
                with self.subTest(fold=fold,field=key),self.assertRaises(ValueError):
                    train.validate_imported_history(dict(history,**{key:value}),job,cfg,plan)

    def test_joint_analysis_rejects_incompatible_evaluation_protocols_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary,patch.object(m,'local_path',side_effect=Path):
            root=Path(temporary);ae=root/'ae';f=root/'f'
            manifest={'configuration':train.configuration(),'configuration_sha256':'cfg','group_registry_sha256':'groups'}
            protocol={'configuration_sha256':'cfg','variants':list('ABCDE'),'test_ids':['one'],
                      'conditions':['clean'],'device':'cpu','ap_basis':'validator_tp_masks_before_clipping'}
            write_json(ae/'test/protocol.json',protocol)
            from scripts.hagrid import evaluate
            explicit = dict(protocol, variants=['F'], schema_version=1,
                            evaluation=evaluate.evaluation_metadata(ae, manifest['configuration']))
            write_json(f/'test/protocol.json', explicit)
            self.assertEqual(evaluate.evaluation_profile(ae, manifest, list('ABCDE')),
                             evaluate.evaluation_profile(f, manifest, ['F']))
            mutations={'configuration_sha256':'other','variants':['A'],'test_ids':['other'],
                       'conditions':['clean','jpeg_50'],'device':'0','ap_basis':'clipped_boxes',
                       'inference':{'confidence':.25}, 'schema_version':2,
                       'evaluation':{'device':'cpu','inference':{'confidence':.25}}}
            for key,value in mutations.items():
                write_json(f/'test/protocol.json',dict(protocol,variants=['F'],**{key:value}) if key!='variants'
                           else dict(protocol,variants=value))
                with self.subTest(field=key),patch.object(train,'completed',return_value=manifest):
                    with self.assertRaisesRegex(ValueError,'Evaluation|Unknown'):
                        m.combine_series(ae,f,root/'out')
                    self.assertFalse((root/'out').exists())

    def test_public_bootstrap_without_pickle_preserves_scores(self):
        import numpy as np
        import pandas as pd
        scores=np.arange(24,dtype=np.float64).reshape(4,6)/100
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'bootstrap.npz'
            m.save_public_bootstrap(path,pd.Index(list('ABCDEF')),scores)
            with np.load(path,allow_pickle=False) as saved:
                self.assertEqual(saved['variants'].dtype.kind,'U')
                self.assertEqual(saved['variants'].tolist(),list('ABCDEF'))
                self.assertEqual(saved['scores'].dtype,scores.dtype)
                self.assertEqual(saved['scores'].tobytes(),scores.tobytes())
        with np.load(ROOT/'results/hagrid/statistics/current_bootstrap.npz',allow_pickle=False) as saved:
            self.assertEqual(saved['variants'].tolist(),list('ABCDEF'))
            self.assertEqual(saved['scores'].shape,(2000,6))
            self.assertTrue(np.isfinite(saved['scores']).all())

    def test_cli_evaluates_robustness_by_default(self):
        import sys
        from scripts.hagrid import evaluate
        with patch.object(sys,'argv',['mixed','evaluate','--series','fixture','--finals-only']), patch.object(evaluate,'evaluate_finals') as run, patch.object(m,'refresh',return_value={}):
            m.main()
        self.assertTrue(run.call_args.kwargs['noise'])
        self.assertTrue(run.call_args.kwargs['finals_only'])

    def test_joint_analysis_checks_truth_and_rebuilds_six_paired_columns(self):
        import numpy as np
        import pandas as pd
        from scripts.metrics import save_ap_statistics
        from scripts.hagrid import evaluate
        with tempfile.TemporaryDirectory() as temporary, patch.object(m,'local_path',side_effect=Path), patch.object(m,'relative',side_effect=str):
            root=Path(temporary);ae=root/'ae';f=root/'f';cfg={'seed':7}
            manifests=[]
            for series,names in [(ae,'ABCDE'),(f,'F')]:
                series.mkdir();(series/'test').mkdir();(series/'analysis').mkdir()
                manifests.append({'jobs':[{'variant':v,'fold':None} for v in names],
                                  'configuration':cfg,'configuration_sha256':'cfg','group_registry_sha256':'groups'})
                write_json(series/'test/protocol.json',{'configuration_sha256':'cfg','variants':list(names),
                    'test_ids':['one'],'conditions':['clean','noise'],'device':'cpu',
                    'ap_basis':'validator_tp_masks_before_clipping'})
                write_json(series/'test/evaluation_receipt.json',{'protocol_frozen_before_test':'cfg'})
                summary={condition:{v:{'variant':v,'map50_95':.5} for v in names} for condition in ['clean','noise']}
                write_json(series/'test/metrics.json',summary)
                for condition in summary:
                    for v in names:
                        folder=series/'test'/f'{condition}_{v}';folder.mkdir()
                        write_json(folder/'ground_truth.json',{'rows':[{'source_id':'one','cv_group_id':'g','labels':['like'],'bboxes':[[0,0,1,1]]}]})
                        write_json(folder/'result.json',{'ap_basis':'validator_tp_masks_before_clipping'})
                        save_ap_statistics(folder/'ap_statistics.npz',[{'source_id':'one','cv_group_id':'g',
                            'conf':[.8],'tp':[[True]*10],'pred_cls':[0],'target_cls':[0]}])
                for name in ['cv_runs','final_validation','epoch_metrics','computational_costs','per_class','ap_reconstruction','robustness','test_models']:
                    pd.DataFrame([{'variant':v} for v in names] if name!='cv_runs' or names=='F' else [],columns=['variant']).to_csv(series/'analysis'/(name+'.csv'),index=False)
            with patch.object(train,'completed',side_effect=manifests), patch.object(evaluate,'resampled_ap',return_value=np.array([.5])):
                m.combine_series(ae,f,root/'joint',repeats=5)
            self.assertEqual(list(pd.read_csv(root/'joint/bootstrap_replicates.csv').columns),list('ABCDEF'))
            self.assertEqual(len(pd.read_csv(root/'joint/bootstrap_intervals.csv')),12)
            self.assertEqual(set(pd.read_csv(root/'joint/cv_runs.csv').variant),{'F'})
            write_json(f/'test/clean_F/ground_truth.json',{'rows':[]})
            with patch.object(train,'completed',side_effect=manifests):
                with self.assertRaisesRegex(ValueError,'Test objects'):m.combine_series(ae,f,root/'bad')
            self.assertFalse((root/'bad').exists())


def read_json(path):
    return json.loads(Path(path).read_text())


class CostAccountingTests(unittest.TestCase):
    def test_E_cost_flag_depends_on_actual_process_record(self):
        import pandas as pd
        from scripts.compare import incomplete_wall_time
        self.assertFalse(incomplete_wall_time(pd.DataFrame([{'variant':'E','train_seconds':3}])))
        self.assertTrue(incomplete_wall_time(pd.DataFrame([{'variant':'E','resumed':True,'complete_process_seconds':None}])))
        self.assertFalse(incomplete_wall_time(pd.DataFrame([{'variant':'E','resumed':True,'complete_process_seconds':10}])))


if __name__ == '__main__':
    unittest.main()
