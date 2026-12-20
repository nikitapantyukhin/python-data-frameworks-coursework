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
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scripts.fastfood.prepare import normalize_text, rubric_set, weak_label_from_rating, assign_brand_splits, BRAND_MATCH_RULE, build_eligible_pool, match_brand, sample_by_quotas
from scripts.metrics import cohens_kappa, bbox_iou_xywh
from scripts.common import ROOT, read, read_jsonl, result_table
from scripts.fastfood.prepare import annotation_labels
from scripts.hagrid.prepare import annotation_boxes
class FastfoodPipelineTests(unittest.TestCase):
    def test_normalization_collapses_case_punctuation_and_spaces(self) -> None:
        self.assertEqual(normalize_text("  Очень,  ВКУСНО!!! "), "очень вкусно")

    def test_rubric_parsing_uses_exact_components(self) -> None:
        self.assertEqual(
            rubric_set("Кафе; Быстрое питание;Ресторан"),
            {"Кафе", "Быстрое питание", "Ресторан"},
        )

    def test_rating_to_weak_label_policy(self) -> None:
        self.assertEqual(
            [
                weak_label_from_rating(value)
                for value in (0, 1, 2, 3, 4, 5, None, pd.NA)
            ],
            [-1, 0, 0, -1, 1, 1, -1, -1],
        )

    def test_kappa_uses_independent_labels(self) -> None:
        left = pd.Series([0, 0, 1, 1])
        right = pd.Series([0, 1, 1, 1])
        self.assertAlmostEqual(cohens_kappa(left, right), 0.5)
class GeoBrandPipelineTests(unittest.TestCase):
    def test_brand_whitelist_requires_exact_rubric(self) -> None:
        self.assertEqual(
            match_brand("KFC Авто", "Быстрое питание;Кафе"),
            ("KFC", BRAND_MATCH_RULE),
        )
        self.assertEqual(
            match_brand("ROSTIC'S АВТО", "Быстрое питание"),
            ("Rostic's", BRAND_MATCH_RULE),
        )
        self.assertEqual(match_brand("БК", "Быстрое питание"), (None, None))
        self.assertEqual(match_brand("KFC", "Товары для здоровья"), (None, None))
        self.assertEqual(match_brand("McDonald's", "Быстрое питание"), (None, None))

    def test_pool_removes_label_conflicts_cross_brand_and_duplicates(self) -> None:
        frame = pd.DataFrame(
            {
                "address": [f"a{i}" for i in range(9)],
                "name_ru": [
                    "KFC",
                    "KFC Авто",
                    "KFC",
                    "Бургер Кинг",
                    "KFC",
                    "Бургер Кинг",
                    "Rostic's",
                    "Вкусно — и точка",
                    "KFC",
                ],
                "rubrics": ["Быстрое питание"] * 8 + ["Кафе"],
                "rating": [1, 1, 1, 5, 1, 1, 1, 3, 1],
                "text": [
                    "unique kfc",
                    "same duplicate",
                    "same duplicate!",
                    "label conflict",
                    "label conflict",
                    "cross brand text",
                    "cross brand text",
                    "excluded rating",
                    "wrong rubric",
                ],
            }
        )
        pool, summary = build_eligible_pool(frame)
        self.assertEqual(pool["text"].tolist(), ["unique kfc", "same duplicate"])
        self.assertEqual(summary["normalized_duplicate_extra"], 1)
        self.assertEqual(summary["label_conflict_groups"], 1)
        self.assertEqual(summary["cross_brand_duplicate_groups"], 2)

    def test_quota_sample_is_exact_and_deterministic(self) -> None:
        rows = []
        for brand in ("KFC", "Burger King"):
            for label in (0, 1):
                for index in range(8):
                    rows.append(
                        {
                            "source_id": f"{brand}:{label}:{index}",
                            "brand": brand,
                            "weak_label": label,
                        }
                    )
        pool = pd.DataFrame(rows)
        quotas = {"KFC": 3, "Burger King": 2}
        first = sample_by_quotas(pool, quotas, 42)
        second = sample_by_quotas(pool, quotas, 42)
        self.assertEqual(first["source_id"].tolist(), second["source_id"].tolist())
        self.assertEqual(
            pd.crosstab(first["brand"], first["weak_label"]).to_dict(),
            {0: {"Burger King": 2, "KFC": 3}, 1: {"Burger King": 2, "KFC": 3}},
        )

    def test_brand_split_quotas_are_exact(self) -> None:
        rows = []
        for label in (0, 1):
            for index in range(6):
                rows.append(
                    {
                        "source_id": f"KFC:{label}:{index}",
                        "brand": "KFC",
                        "weak_label": label,
                    }
                )
        result = assign_brand_splits(
            pd.DataFrame(rows),
            {"KFC": {"train": 4, "validation": 1, "test": 1}},
            42,
        )
        for label in (0, 1):
            counts = result.loc[result["weak_label"].eq(label), "split"].value_counts()
            self.assertEqual(counts.to_dict(), {"train": 4, "test": 1, "validation": 1})

class SavedDataTests(unittest.TestCase):
    def test_saved_split_matches_original_brand_rule(self):
        from scripts.fastfood.prepare import assign_brand_splits
        frame=result_table('fastfood','original_metadata')
        cfg=read(ROOT/'configs/fastfood_experiment.json')
        restored=assign_brand_splits(frame.drop(columns=['split']),cfg['split_quotas_per_brand_and_label'],cfg['random_seed']+1)
        self.assertEqual(restored.set_index('source_id')['split'].to_dict(),frame.set_index('source_id')['split'].to_dict())

    def test_original_sizes_and_balanced_classes(self):
        text=result_table('fastfood','original_metadata');images=result_table('hagrid','image_metadata')
        self.assertEqual(len(text),1000);self.assertEqual(text.label.value_counts().to_dict(),{0:500,1:500})
        images=images[images.source.eq('original')]
        self.assertEqual(len(images),4000);self.assertEqual(set(images.label.value_counts()),{1000})

    def test_unchanged_two_exports_and_final_manual_counts(self):
        for ds,loader in [('fastfood',annotation_labels),('hagrid',annotation_boxes)]:
            values=[loader(ROOT/f'annotation/{ds}/participant_{i}.json') for i in [1,2]]
            self.assertEqual([len(x) for x in values],[200,200])
        final=read_jsonl(ROOT/'annotation/hagrid/final.jsonl')
        self.assertEqual(len(final),200);self.assertEqual(sum(len(r['bboxes']) for r in final),203)

    def test_annotation_agreement_is_computed_from_exports(self):
        a,b=[annotation_labels(ROOT/f'annotation/fastfood/participant_{i}.json').set_index('source_id') for i in [1,2]]
        self.assertEqual(int(a.label.eq(b.label).sum()),199)
        self.assertAlmostEqual(cohens_kappa(a.label,b.label),.99)
        a,b=[{r['source_id']:r for r in annotation_boxes(ROOT/f'annotation/hagrid/participant_{i}.json')} for i in [1,2]]
        self.assertTrue(all(a[k]['label']==b[k]['label'] for k in a))
        mean=np.mean([bbox_iou_xywh(a[k]['bbox'],b[k]['bbox']) for k in a])
        self.assertAlmostEqual(mean,read(ROOT/'results/hagrid/annotation/annotation_agreement.json')['iou_mean'],places=12)

    def test_geometry_is_positive_inside_frame(self):
        frame=result_table('hagrid','image_metadata')
        self.assertTrue(frame.bbox_area.gt(0).all());self.assertTrue(frame.bbox_area.le(1).all())
        self.assertTrue(frame.bbox_center_x.between(0,1).all());self.assertTrue(frame.bbox_center_y.between(0,1).all())


@unittest.skipUnless((ROOT/'data/annotations/hagrid/hagrid_training_final_metadata.json').exists(),
                     'Full local HaGRID data and historical snapshot required')
class HaGRIDManualMeanTests(unittest.TestCase):
    """Annotation/data checks only: no training, inference or experiment metrics."""
    @classmethod
    def setUpClass(cls):
        from scripts.hagrid.prepare import build_manual_annotations
        cls.final=read_jsonl(ROOT/'annotation/hagrid/final.jsonl')
        cls.rebuilt=build_manual_annotations()
        cls.by_id={r['source_id']:r for r in cls.final}
        cls.exports=[annotation_boxes(ROOT/f'annotation/hagrid/participant_{i}.json') for i in [1,2]]
        cls.metadata=read(ROOT/'data/annotations/hagrid/hagrid_training_final_metadata.json')
        historical=cls.metadata['historical_experiment_inputs']
        cls.snapshot=ROOT/historical['catalog.jsonl']['path'].split('/files/')[0]/'files'
        cls.old_catalog=read_jsonl(cls.snapshot/'data/processed/experiments/hagrid/catalog.jsonl')
        cls.old_plan=read(cls.snapshot/'data/processed/experiments/hagrid/plan.json')

    def test_all_200_pairs_are_arithmetic_means(self):
        from scripts.hagrid.prepare import match_annotation_boxes
        pairs=match_annotation_boxes(*self.exports)
        self.assertEqual(len(pairs),200)
        for a,b,iou in pairs:
            self.assertGreater(iou,.9)
            row=self.by_id[a['source_id']]
            self.assertEqual(row['bboxes'][0],[(x+y)/2 for x,y in zip(a['bbox'],b['bbox'])])
            provenance=row['annotation_provenance'][0]
            self.assertEqual(provenance['origin'],'arithmetic_mean_of_two_participants')
            self.assertEqual(provenance['exports'],self.metadata['exports'])
            self.assertEqual(provenance['participant_bboxes_xywh'],[a['bbox'],b['bbox']])

    def test_all_203_boxes_and_exif_dimensions_are_valid(self):
        from scripts.experiments import xywh_to_yolo
        self.assertEqual(len(self.final),200)
        self.assertEqual(sum(len(r['bboxes']) for r in self.final),203)
        self.assertEqual(Counter(c for r in self.final for c in r['labels']),dict(like=52,dislike=50,palm=50,fist=51))
        dimensions=[{r['source_id']:(r['width'],r['height']) for r in annotation_boxes(
            ROOT/f'annotation/hagrid/participant_{i}.json',include_metadata=True)} for i in [1,2]]
        for row in self.final:
            with Image.open(ROOT/row['path']) as image:
                orientation=int(image.getexif().get(274,1))
                size=image.size[::-1] if orientation in (5,6,7,8) else image.size
            self.assertEqual(size,(row['width'],row['height']))
            for export in dimensions:self.assertEqual(export[row['source_id']],size)
            self.assertEqual(len(row['bboxes']),len(row['labels']))
            self.assertEqual(row['yolo_boxes'],[[('like','dislike','palm','fist').index(c),*xywh_to_yolo(b)]
                for c,b in zip(row['labels'],row['bboxes'])])

    def test_three_technical_boxes_and_provenance_are_unchanged(self):
        old={r['source_id']:r for r in self.old_catalog if r['source']=='manual'}
        multi=[r for r in self.final if len(r['bboxes'])>1]
        self.assertEqual({r['source_id'] for r in multi},{'hagrid_manual:'+n for n in ['022','068','110']})
        for row in multi:
            prior=old[row['source_id']]
            self.assertEqual(row['bboxes'][1:],prior['bboxes'][1:])
            self.assertEqual(row['annotation_provenance'][1:],prior['annotation_provenance'][1:])
            self.assertFalse(row['annotation_provenance'][1]['independent_human_annotation'])

    def test_sources_and_all_manual_photographs_are_unchanged(self):
        from scripts.common import sha256
        expected=['0cb7a7ffefdbb38f0c9518146c8d8ebe936693e590ed9d398dab9af838ee1539',
                  'fe29c25ef72451196ef8ff55df51f99e9406236b9643f56d3339804c9a4400ca']
        for i,digest in enumerate(expected,1):
            self.assertEqual(sha256(ROOT/f'annotation/hagrid/participant_{i}.json'),digest)
            self.assertEqual(sha256(ROOT/f'data/annotations/hagrid/hagrid_labeled_participant_{i}.json'),digest)
        for row in self.old_catalog:
            if row['source']=='manual':self.assertEqual(sha256(ROOT/row['path']),row['sha256'])

    def test_jsonl_catalog_and_yolo_files_are_synchronized(self):
        from scripts.experiments import safe_name
        self.assertEqual((ROOT/'annotation/hagrid/final.jsonl').read_bytes(),
                         (ROOT/'data/annotations/hagrid/hagrid_training_final.jsonl').read_bytes())
        manual=[r for r in read_jsonl(ROOT/'data/processed/experiments/hagrid/catalog.jsonl') if r['source']=='manual']
        self.assertEqual(manual,self.final)
        for row in manual:
            path=ROOT/'data/processed/experiments/hagrid/labels'/(safe_name(row['source_id'])+'.txt')
            actual=[[float(v) for v in line.split()] for line in path.read_text().splitlines()]
            np.testing.assert_allclose(actual,row['yolo_boxes'],atol=1e-9,rtol=0)

    def test_rebuilding_uses_exports_and_is_order_independent(self):
        from scripts.hagrid.prepare import build_manual_annotations, match_annotation_boxes
        self.assertEqual(self.rebuilt,self.final)
        templates=deepcopy(list(reversed(self.final)))
        for row in templates:row['bboxes']=[[0,0,.1,.1]];row['annotation_provenance']=[]
        self.assertEqual(build_manual_annotations(template_rows=templates),self.final)
        expected=match_annotation_boxes(*self.exports)
        self.assertEqual(match_annotation_boxes(list(reversed(self.exports[0])),list(reversed(self.exports[1]))),expected)

    def test_multiple_same_class_objects_are_matched_by_iou(self):
        from scripts.hagrid.prepare import match_annotation_boxes
        def box(x):return dict(source_id='photo',label='like',bbox=[x,.1,.2,.3])
        pairs=match_annotation_boxes([box(.1),box(.6)],[box(.61),box(.11)])
        self.assertEqual([(a['bbox'][0],b['bbox'][0]) for a,b,_ in pairs],[(.1,.11),(.6,.61)])

    def test_missing_objects_classes_and_low_iou_require_review(self):
        from scripts.hagrid.prepare import match_annotation_boxes
        left=[dict(source_id='a',label='like',bbox=[0,0,.2,.2])]
        for right in [[],[dict(left[0],source_id='b')],[dict(left[0],label='fist')],
                      [left[0],left[0]],[dict(left[0],bbox=[.8,.8,.2,.2])]]:
            with self.subTest(right=right),self.assertRaises(ValueError):match_annotation_boxes(left,right)

    def test_original_synthetic_groups_splits_and_historical_bindings_are_unchanged(self):
        from scripts.common import sha256
        catalog=read_jsonl(ROOT/'data/processed/experiments/hagrid/catalog.jsonl')
        self.assertEqual([r for r in catalog if r['source']!='manual'],[r for r in self.old_catalog if r['source']!='manual'])
        old={r['source_id']:r for r in self.old_catalog}
        for row in self.final:
            for key in ['source_id','path','sha256','pixel_sha256','primary_class','label','group_id','cv_group_id','split']:
                self.assertEqual(row[key],old[row['source_id']][key])
        plan=read(ROOT/'data/processed/experiments/hagrid/plan.json')
        for key in ['cv','final']:self.assertEqual(plan[key],self.old_plan[key])
        for path in ['data/processed/hagrid_experiment/original.jsonl','data/synthetic/hagrid/annotations.jsonl']:
            self.assertEqual(sha256(ROOT/path),self.old_plan['input_sha256'][path])
        for entry in self.metadata['historical_experiment_inputs'].values():self.assertEqual(sha256(ROOT/entry['path']),entry['sha256'])
        for path in (ROOT/'.local/hagrid_main_import/20261214_134855/results/main').glob('*/identity.json'):
            identity=read(path)
            self.assertEqual(identity['catalog_sha256'],self.metadata['historical_experiment_inputs']['catalog.jsonl']['sha256'])
            for sid,_,boxes in identity['train']:self.assertEqual(boxes,old[sid]['yolo_boxes'])

    def test_hand_statistics_cache_invalidates_only_changed_annotations(self):
        from scripts.hagrid.quality import statistics_record_signature, partition_statistics_cache, load_config
        config=load_config();rows=deepcopy(self.final[:2])
        saved=[dict(source_id=r['source_id'],annotation_signature=statistics_record_signature(r,config)) for r in rows]
        kept,pending=partition_statistics_cache(rows,saved,config)
        self.assertEqual(len(kept),2);self.assertEqual(pending,[])
        rows[0]['bboxes'][0][0]+=.001
        kept,pending=partition_statistics_cache(rows,saved,config)
        self.assertEqual([r['source_id'] for r in pending],[rows[0]['source_id']])
        self.assertEqual([r['source_id'] for r in kept],[rows[1]['source_id']])
        self.assertNotEqual(statistics_record_signature(rows[1],config),
                            statistics_record_signature(rows[1],dict(config,dark_luminance_max=6)))
        self.assertEqual(len(partition_statistics_cache(rows,[{'source_id':r['source_id']} for r in rows],config)[1]),2)

    def test_cached_roi_values_change_with_boxes_without_changing_full_image_statistics(self):
        from scripts.hagrid.quality import hand_characteristics, visual_characteristics, load_config
        image=Image.new('RGB',(20,10),'black');image.paste('white',(10,0,20,10));config=load_config()
        full=visual_characteristics(image,config)
        self.assertEqual(hand_characteristics(image,[[0,0,.5,1]],config)['hand_brightness'],0)
        self.assertEqual(hand_characteristics(image,[[.5,0,.5,1]],config)['hand_brightness'],1)
        self.assertEqual(visual_characteristics(image,config),full)

    def test_saved_descriptions_and_cache_signatures_match_current_manual(self):
        from scripts.hagrid.quality import bbox_records, describe, statistics_record_signature, load_config
        boxes=bbox_records([dict(r,dataset='Manual') for r in self.final])
        summary=read(ROOT/'results/hagrid/synthetic_quality/image_quality.json')['Manual']
        for key in summary['bbox']:self.assertEqual(summary['bbox'][key],describe(boxes[key]))
        ledger={r['source_id']:r for r in read_jsonl(ROOT/'.local/hagrid_synthetic_quality/image_statistics.jsonl')}
        for row in self.final:self.assertEqual(ledger[row['source_id']]['annotation_signature'],statistics_record_signature(row,load_config()))

    def test_stale_cached_roi_is_replaced_without_duplicate_ids(self):
        from scripts.hagrid.quality import statistics_job, partition_statistics_cache, load_config
        from scripts.common import sha256, write_jsonl
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'input.png';image=Image.new('RGB',(20,10),'black')
            image.paste('white',(10,0,20,10));image.save(path)
            row=dict(source_id='photo',parent_source_id='photo',dataset='Manual',path=str(path),
                     sha256=sha256(path),width=20,height=10,labels=['palm'],bboxes=[[0,0,.5,1]])
            config=load_config();ledger=Path(directory)/'image_statistics.jsonl'
            old=statistics_job((row,row,config,{}));write_jsonl(ledger,[old])
            row['bboxes']=[[.5,0,.5,1]]
            kept,pending=partition_statistics_cache([row],read_jsonl(ledger),config)
            write_jsonl(ledger,kept+[statistics_job((r,r,config,{})) for r in pending])
            refreshed=read_jsonl(ledger)
            self.assertEqual(len(refreshed),1)
            self.assertEqual(old['hand_brightness'],0);self.assertEqual(refreshed[0]['hand_brightness'],1)
            self.assertEqual(old['brightness'],refreshed[0]['brightness'])
            self.assertEqual(partition_statistics_cache([row],refreshed,config)[1],[])
