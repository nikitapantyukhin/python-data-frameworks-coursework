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
from scripts.fastfood.augment import METHODS, all_rows, dedup_key, generate_synonyms, make_record, near_matches, protected_tokens, read_jsonl, synonym_candidates, targets, validate, write_jsonl
from scripts.hagrid import augment as aug
class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame([
            {"source_id": "geo:1", "text": "Ждали заказ, очень грязно.", "label": 0, "split": "train", "group_id": "g1"},
            {"source_id": "geo:2", "text": "Сотрудники очень грубые.", "label": 0, "split": "train", "group_id": "g2"},
            {"source_id": "geo:3", "text": "Здесь вежливый персонал.", "label": 1, "split": "train", "group_id": "g3"},
            {"source_id": "geo:4", "text": "Прекрасные сотрудники.", "label": 1, "split": "train", "group_id": "g4"},
            {"source_id": "geo:5", "text": "Ужасная еда на вокзале.", "label": 0, "split": "validation", "group_id": "g5"},
            {"source_id": "geo:6", "text": "Шикарные бургеры у метро.", "label": 1, "split": "test", "group_id": "g6"},
        ])
        self.manual = pd.DataFrame([{"source_id": "otzyvru:1", "text": "Вечером здесь ужасно шумно.", "label": 0}])
        self.parent = self.original.iloc[0].to_dict()
        self.row = make_record(self.parent, "Заказ ожидали, кругом очень грязно.", METHODS[1])

    def reasons(self, rows):
        return {reason for issue in validate(rows, self.original, self.manual) for reason in issue["reasons"]}

    def test_valid_schema_and_parent_group(self):
        self.assertEqual(self.reasons([self.row]), set())
        self.assertEqual(self.row["group_id"], "g1")
        self.assertEqual(self.row["label"], 0)
        self.assertNotEqual(self.row["source_id"], "geo:1")

    def test_missing_field_and_empty_text(self):
        row = dict(self.row)
        del row["group_id"]
        self.assertTrue(any(r.startswith("missing_fields") for r in self.reasons([row])))
        row = make_record(self.parent, "   ", METHODS[1])
        self.assertIn("empty_text", self.reasons([row]))

    def test_invalid_text_and_identifier_types_return_validation_errors(self):
        for text in (None, 123, []):
            self.assertIn("empty_text", self.reasons([dict(self.row, text=text)]))
        self.assertIn("invalid_id", self.reasons([dict(self.row, source_id=[])]))
        self.assertIn("parent_not_in_original_train", self.reasons([dict(self.row, parent_source_id=[])]))

    def test_labels_cannot_change_or_be_boolean(self):
        for label in (1, 2, True, "0"):
            row = dict(self.row, label=label)
            self.assertTrue(self.reasons([row]) & {"label_mismatch", "invalid_label"})

    def test_duplicate_ids_and_normalized_texts(self):
        self.assertIn("duplicate_id", self.reasons([self.row, self.row]))
        other = make_record(self.parent, self.row["text"].upper() + "!!!", METHODS[1])
        self.assertIn("normalized_duplicate", self.reasons([self.row, other]))

    def test_original_and_manual_collisions_are_filtered(self):
        for text in list(self.original.text) + list(self.manual.text):
            row = make_record(self.parent, text.upper() + "!", METHODS[1])
            self.assertIn("normalized_duplicate", self.reasons([row]))

    def test_validation_test_manual_and_unknown_parents_rejected(self):
        for source_id in ("geo:5", "geo:6", "otzyvru:1", "geo:404"):
            row = dict(self.row, parent_source_id=source_id)
            self.assertIn("parent_not_in_original_train", self.reasons([row]))

    def test_provenance_and_group_must_match(self):
        for field, value in (("split", "test"), ("source_type", "geo_reviews"), ("is_synthetic", "true")):
            self.assertIn("invalid_provenance", self.reasons([dict(self.row, **{field: value})]))
        self.assertIn("group_mismatch", self.reasons([dict(self.row, group_id="own_group")]))

    def test_method_and_content_id_are_checked(self):
        self.assertIn("invalid_method", self.reasons([dict(self.row, augmentation_method="back_translation")]))
        self.assertIn("id_content_mismatch", self.reasons([dict(self.row, source_id="synthetic:fake")]))

    def test_negations_numbers_and_literal_newlines(self):
        self.assertEqual(protected_tokens("не вкусно\\nНи разу, 12:30"), protected_tokens("Не вкусно\nни разу: 12:30"))
        parent = dict(self.parent, text="Не ждали 15 минут, без соуса.")
        original = self.original.copy()
        original.loc[0, "text"] = parent["text"]
        for text in ("Ждали 15 минут, без соуса.", "Не ждали 16 минут, без соуса."):
            row = make_record(parent, text, METHODS[1])
            self.assertIn("negation_or_number_changed", str(validate([row], original, self.manual)))

    def test_stronger_normalization(self):
        self.assertEqual(dedup_key("ЁЖИК!\\nЧисто"), dedup_key("ежик чисто"))

    def test_near_holdout_and_expected_parent_similarity(self):
        holdout = [{"source_id": "geo:99", "split": "test", "text": "Отличная горячая еда, уютный зал и очень приятные сотрудники вечером."}]
        self.assertTrue(near_matches("Отличная горячая еда, уютный зал и очень приятные сотрудники днём.", holdout))
        self.assertFalse(near_matches("Совершенно иной отзыв о парковке.", holdout))
        row = make_record(self.parent, "Ожидали заказ, очень грязно.", METHODS[0])
        self.assertNotIn("near_holdout", self.reasons([row]))

    def test_synonyms_reproducible_and_balanced(self):
        lexicon = {"ждали": ["ожидали"], "очень": ["весьма"], "сотрудники": ["работники"], "здесь": ["тут"], "вежливый": ["обходительный"]}
        left, _ = generate_synonyms(self.original, self.manual, lexicon, 42)
        right, _ = generate_synonyms(self.original, self.manual, lexicon, 42)
        self.assertEqual(left, right)
        self.assertEqual(len(left), 3)
        self.assertEqual(sum(r["label"] == 0 for r in left), 2)
        self.assertEqual(self.reasons(left), set())

    def test_synonyms_protect_negations_quotes_numbers_and_case(self):
        import random
        text = 'Не очень; "Очень"; около ресторана; около 15 минут; СОТРУДНИКИ.'
        candidates = list(synonym_candidates(text, {"очень": ["весьма"], "около": ["примерно"], "сотрудники": ["работники"]}, random.Random(0)))
        self.assertEqual(candidates, ['Не очень; "Очень"; около ресторана; примерно 15 минут; СОТРУДНИКИ.'])

    def test_exhausted_dictionary_reports_shortfall(self):
        rows, log = generate_synonyms(self.original, self.manual, {}, 42)
        self.assertEqual(rows, [])
        self.assertEqual(log["target"], {0: 2, 1: 1})
        errors = validate(rows, self.original, self.manual, require_target=True)
        self.assertEqual(len(errors), 4)

    def test_target_based_on_original_not_manual_or_train_size(self):
        self.assertEqual(targets(self.original), {0: 2, 1: 1})
        odd = self.original.iloc[:-1]
        self.assertEqual(sum(targets(odd).values()) * 2, 6)

    def test_complete_target_counts_and_overproduction(self):
        rows = []
        for method in METHODS:
            for word, parent in zip(("первый", "второй", "третий"), self.original.iloc[:3].to_dict("records")):
                rows.append(make_record(parent, f"Отдельный {word} вариант {method}.", method))
        self.assertEqual(validate(rows, self.original, self.manual, require_target=True), [])
        extra = make_record(self.parent, "Ещё один отдельный отзыв.", METHODS[0])
        self.assertIn("target:", str(validate(rows + [extra], self.original, self.manual, require_target=True)))

    def test_file_method_mismatch_is_not_silently_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_jsonl(output / "synonym_replacement.jsonl", [self.row])
            with self.assertRaises(ValueError):
                all_rows(output)
class HagridAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.c = aug.load_config()
        self.image = Image.new("RGB",(100,80),(60,90,100))
        ImageDraw.Draw(self.image).rectangle((20,16,39,31),fill=(230,120,40))
        self.boxes = [[.2,.2,.2,.2],[.6,.5,.1,.25]]
        self.parent = {"source_id":"hagrid:a","path":"source.jpg","width":100,"height":80,
                       "labels":["like","fist"],"bboxes":self.boxes,
                       "group_id":"group-a","user_id":"user-a","split":"train","primary_class":"like"}

    def test_normalized_xywh_validity(self):
        self.assertTrue(aug.valid_boxes(self.parent["labels"],self.boxes,{"like","fist","no_gesture"}))
        for boxes in ([[0,0,0,1]],[[.9,0,.2,.2]],[[0,0,float("nan"),1]],[[0,0,-1,1]]):
            self.assertFalse(aug.valid_boxes(["like"],boxes,{"like"}))
        self.assertFalse(aug.valid_boxes(["unknown"],[[0,0,1,1]],{"like"}))
        self.assertFalse(aug.valid_boxes(["like"],self.boxes,{"like"}))

    def test_known_translation_all_boxes_and_pixels(self):
        matrix = aug.affine_matrix(100,80,shift_x=.1,shift_y=.05)
        actual = aug.transform_boxes(self.boxes,100,80,matrix)
        np.testing.assert_allclose(actual,[[.3,.25,.2,.2],[.7,.55,.1,.25]],atol=1e-12)
        image,boxes,_ = aug.apply_transform(self.image,self.boxes,"geometric",dict(angle_degrees=0,scale=1,shift_x=.1,shift_y=.05))
        self.assertEqual(image.getpixel((35,25)),self.image.getpixel((25,21)))
        np.testing.assert_allclose(boxes,actual)

    def test_known_scaling_around_image_center(self):
        matrix = aug.affine_matrix(100,80,scale=.8)
        np.testing.assert_allclose(aug.transform_boxes([self.boxes[0]],100,80,matrix),[[.26,.26,.16,.16]],atol=1e-12)

    def test_known_rotation_nonsquare_image(self):
        # 90° используется только как аналитический тест математики, не генерации.
        matrix = aug.affine_matrix(100,80,angle_degrees=90)
        np.testing.assert_allclose(aug.transform_boxes([self.boxes[0]],100,80,matrix),[[.58,.125,.16,.25]],atol=1e-12)
        rotated,_,_ = aug.apply_transform(self.image,[self.boxes[0]],"geometric",dict(angle_degrees=90,scale=1,shift_x=0,shift_y=0))
        y,x = np.where(np.all(np.asarray(rotated)==(230,120,40),axis=2))
        self.assertEqual((x.min(),y.min(),x.max()+1,y.max()+1),(58,10,74,30))

    def test_reject_entire_multi_object_candidate_if_one_object_lost(self):
        matrix = aug.affine_matrix(100,80,shift_x=.4)
        with self.assertRaisesRegex(ValueError,"object_outside_image"):
            aug.transform_boxes(self.boxes,100,80,matrix)

    def test_photometric_keeps_geometry_and_changes_pixels(self):
        image,boxes,matrix = aug.apply_transform(self.image,self.boxes,"photometric",dict(brightness=1.08,contrast=.95,saturation=1.04))
        self.assertEqual(boxes,self.boxes)
        self.assertEqual(image.size,self.image.size)
        self.assertEqual(matrix,np.eye(3).tolist())
        self.assertNotEqual(aug.pixel_hash(image),aug.pixel_hash(self.image))

    def test_hand_patch_quality_detects_clipping_and_contrast_loss(self):
        grey = Image.new("RGB",(100,80),(80,80,80))
        white = Image.new("RGB",grey.size,"white")
        self.assertEqual(aug.photometric_hand_quality(grey,white,[[0,0,1,1]]),"hand_clipping_increase")
        self.assertEqual(aug.photometric_hand_quality(self.image,grey,[[0,0,1,1]]),"hand_contrast_loss")
        self.assertIsNone(aug.photometric_hand_quality(self.image,self.image,self.boxes))

    def test_parameters_reproducible_different_per_attempt(self):
        job = {"source_id":"synthetic:hagrid:photometric:000001","method":"photometric"}
        self.assertEqual(aug.parameters_for(job,self.c,0),aug.parameters_for(job,self.c,0))
        self.assertNotEqual(aug.parameters_for(job,self.c,0),aug.parameters_for(job,self.c,1))
        for key,value in aug.parameters_for(job,self.c,0).items():
            self.assertTrue(self.c["photometric"][key][0] <= value <= self.c["photometric"][key][1])

    def test_plan_train_only_unique_ids_and_uniform_parent_use(self):
        rows = [dict(self.parent,source_id=f"image-{i}") for i in range(8)]
        rows += [dict(self.parent,source_id="heldout",split="test"),dict(self.parent,source_id="unknown",split="excluded")]
        c = dict(self.c,target_images=12,prepared_dir=".local/nonexistent_test_preparation")
        plan = aug.make_plan(rows,c)
        self.assertEqual(len(plan),12)
        self.assertEqual(Counter(r["method"] for r in plan),{"geometric":6,"photometric":6})
        self.assertEqual(len({r["source_id"] for r in plan}),12)
        uses = Counter(r["parent_source_id"] for r in plan)
        self.assertEqual(set(uses.values()),{1,2})
        self.assertFalse({"heldout","unknown"}&set(uses))
        self.assertEqual(plan,aug.make_plan(rows,c))
        with self.assertRaises(ValueError):
            aug.make_plan(rows,dict(c,target_images=9))

    def test_near_hash_search_does_not_miss_hamming_four(self):
        from collections import defaultdict
        buckets = defaultdict(list)
        value = 0x123456789ABCDEF0
        aug.add_hash(0,value,buckets,4)
        for mask in ((1<<2)|(1<<15)|(1<<36)|(1<<63),0,7):
            self.assertIn(0,aug.near_candidates(value^mask,buckets,4))
        image = np.zeros((16,16,3),np.uint8)
        self.assertTrue(aug.close_image(value,image,value^7,image,self.c))
        self.assertFalse(aug.close_image(value,image,value,np.full_like(image,255),self.c))

    def test_group_split_keeps_users_exact_and_close_images_together(self):
        rows = []
        hashes = [0,0xffffffffffffffff,0xaaaaaaaaaaaaaaaa,0xaaaaaaaaaaaaaaab]
        for i in range(4):
            rows.append(dict(self.parent,source_id=f"image-{i}",user_id="same-user" if i<2 else f"user-{i}",
                             sha256=f"file-{i}",pixel_sha256=f"pixel-{i}",dhash_64=f"{hashes[i]:016x}"))
        thumbs = np.zeros((4,16,16,3),np.uint8)
        summary = aug.group_sources(rows,thumbs,self.c)
        self.assertEqual(rows[0]["group_id"],rows[1]["group_id"])
        self.assertEqual(rows[2]["group_id"],rows[3]["group_id"])
        self.assertEqual(rows[2]["split"],rows[3]["split"])
        self.assertEqual(len(summary["near_pairs_grouped"]),1)
        rows[3]["pixel_sha256"] = rows[2]["pixel_sha256"]
        summary = aug.group_sources(rows,thumbs,self.c)
        self.assertEqual(rows[3]["split"],"excluded")
        self.assertEqual(len(summary["exact_duplicate_pairs"]),1)

    def test_real_render_validation_and_tampered_annotations(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(aug,"ROOT",Path(directory)):
            root = Path(directory)
            self.image.save(root/"source.jpg")
            c = dict(self.c,output_dir="synthetic")
            job = {"source_id":"synthetic:hagrid:photometric:000001","method":"photometric","variant":1}
            record,thumb,_ = aug.render_job((job,self.parent,c,0))
            same,_,_ = aug.render_job((job,self.parent,c,0))
            self.assertEqual(record,same)
            self.assertEqual(aug.validate_record(record,self.parent,c,replay=True)[0],[])
            self.assertTrue(record["is_synthetic"])
            self.assertEqual(record["labels"],self.parent["labels"])
            self.assertEqual(record["bboxes"],self.boxes)
            for change,expected in (({"labels":["dislike","no_gesture"]},"labels_changed"),
                                    ({"group_id":"wrong"},"group_or_user_changed"),
                                    ({"split":"test"},"invalid_provenance"),
                                    ({"hand_landmarks":[]},"stale_annotation_fields")):
                self.assertIn(expected,aug.validate_record(dict(record,**change),self.parent,c)[0])
            wrong = deepcopy(record); wrong["bboxes"][0][0] += .05
            issues,_ = aug.validate_record(wrong,self.parent,c)
            self.assertIn("photometric_boxes_changed",issues)
            self.assertIn("bbox_transform_mismatch",issues)
            self.assertIn("parent_not_in_train",aug.validate_record(record,dict(self.parent,split="test"),c)[0])
            (root/record["path"]).write_bytes(b"broken image")
            self.assertTrue(aug.validate_record(record,self.parent,c)[0])

    def test_geometric_render_replays_and_preserves_multiple_labels(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(aug,"ROOT",Path(directory)):
            self.image.save(Path(directory)/"source.jpg")
            c = dict(self.c,output_dir="synthetic")
            job = {"source_id":"synthetic:hagrid:geometric:000001","method":"geometric","variant":1}
            record,_,_ = aug.render_job((job,self.parent,c,0))
            self.assertEqual(record["labels"],self.parent["labels"])
            self.assertEqual(len(record["bboxes"]),2)
            self.assertEqual(aug.validate_record(record,self.parent,c,replay=True)[0],[])

    def test_broken_source_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"broken.jpg"; path.write_bytes(b"broken")
            row,_ = aug.scan_source((str(path),dict(self.parent)))
            self.assertEqual(row["exclusion"],"unreadable_image")
        self.assertEqual(aug.validate_record({},self.parent,self.c)[0],["missing_fields"])

    def test_statistics_counts_objects_not_images_and_disk_bytes(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(aug,"ROOT",Path(directory)):
            root = Path(directory)
            self.image.save(root/"source.jpg")
            c = dict(self.c,output_dir="synthetic",target_images=2)
            rows = [aug.render_job(({"source_id":f"synthetic:hagrid:{m}:000001","method":m,"variant":1},self.parent,c,0))[0] for m in aug.METHODS]
            stats = aug.statistics([self.parent],rows,c,{"generation_seconds":2,"rejections":{"object_outside_image":3}},{"exclusions":{}})
            self.assertEqual(stats["synthetic_images"],2)
            self.assertEqual(stats["synthetic_objects"],4)
            self.assertEqual(stats["train_class_objects"],{"like":1,"fist":1})
            self.assertEqual(stats["synthetic_class_objects"],{"like":2,"fist":2})
            self.assertEqual(stats["synthetic_to_original_ratio"],2)
            self.assertEqual(stats["rejected_candidates"],3)
            self.assertEqual(stats["synthetic_image_bytes"],sum((root/r["path"]).stat().st_size for r in rows))

    def test_near_holdout_flags_heldout_but_not_own_training_parent(self):
        thumb = np.zeros((16,16,3),np.uint8)
        original = [dict(self.parent,dhash_64="0000000000000000"),dict(self.parent,source_id="test",split="test",dhash_64="0000000000000007")]
        index,buckets = aug.holdout_index(original,np.array([thumb,thumb]),self.c)
        record = {"dhash_64":"0000000000000000"}
        self.assertEqual(aug.near_holdout(record,thumb,index,buckets,self.c),["test"])
        index,buckets = aug.holdout_index(original[:1],np.array([thumb]),self.c)
        self.assertEqual(aug.near_holdout(record,thumb,index,buckets,self.c),[])
