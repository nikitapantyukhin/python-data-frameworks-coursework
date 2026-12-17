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
from scripts import experiments as ex, training
from scripts.common import ROOT, read, result_table
def fixture():
    original = [{"source_id": f"r{i}", "group_id": f"g{i}", "source": "original",
                 "label": i % 2, "method": "none", "text": f"unique text record {i}",
                 "split": "train" if i < 8 else "test" if i == 8 else "validation"} for i in range(10)]
    manual = [{"source_id": f"h{i}", "group_id": f"h{i}", "source": "manual", "split": "train",
               "label": i, "method": "none", "text": f"independent manual text {i}"} for i in range(2)]
    ex.assign_groups(original, manual, "fastfood")
    synthetic = [dict(r, source_id=f's{i}_{method}', parent_source_id=r["source_id"], source="synthetic",
                      method=method, text=f'derivative {i} method {method}')
                 for i, r in enumerate(original[:8]) for method in ("synonym_replacement", "llm_paraphrasing")]
    return original, manual, synthetic

def scope_fixture():
    original, manual, synthetic = fixture()
    catalog = original + manual + synthetic
    scope = ex.make_scope(catalog, original[:6], original[6:8], original[8:], (0, 1),
                          ("synonym_replacement", "llm_paraphrasing"), 42, "fastfood")
    return catalog, scope

class ControlTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(source_id=f"{c}:{m}:{i}", label=c, method=m) for c in range(2) for m in ("a", "b") for i in range(100)]

    def test_exact_balanced_cells(self):
        selected = ex.select_control(self.rows, 200, (0, 1), ("a", "b"), 42)
        self.assertEqual(Counter((r["label"], r["method"]) for r in selected), {(0, "a"): 50, (0, "b"): 50, (1, "a"): 50, (1, "b"): 50})

    def test_reproducible_and_order_independent(self):
        a = ex.select_control(self.rows, 200, (0, 1), ("a", "b"), 42)
        b = ex.select_control(list(reversed(self.rows)), 200, (0, 1), ("a", "b"), 42)
        self.assertEqual(a, b)
        self.assertNotEqual(a, ex.select_control(self.rows, 200, (0, 1), ("a", "b"), 43))

    def test_quality_is_ignored(self):
        changed = [dict(r, perplexity=i * 1e9, fid=-i) for i, r in enumerate(self.rows)]
        ids = lambda rows: [r["source_id"] for r in ex.select_control(rows, 200, (0, 1), ("a", "b"), 42)]
        self.assertEqual(ids(self.rows), ids(changed))

    def test_insufficient_cell_fallback(self):
        rows = [r for r in self.rows if r["method"] == "a"]
        selected = ex.select_control(rows, 17, (0, 1), ("a", "b"), 42)
        self.assertEqual(len(selected), 17)
        self.assertEqual(len({r["source_id"] for r in selected}), 17)

    def test_insufficient_total_fails(self):
        with self.assertRaises(ValueError):
            ex.select_control(self.rows, 401, (0, 1), ("a", "b"), 42)

    def test_unknown_class_fails(self):
        with self.assertRaises(ValueError):
            ex.select_control([dict(source_id="x", label=9, method="a")], 1, (0, 1), ("a",), 42)

class LeakageTests(unittest.TestCase):
    def test_all_six_text_compositions_and_equal_volume(self):
        catalog, scope = scope_fixture()
        self.assertEqual({k: len(v) for k, v in scope["variants"].items()}, dict(A=6, B=8, C=18, D=20, E=8, F=10))
        self.assertTrue(ex.audit_scope(catalog, scope, "fastfood")["passed"])

    def test_F_reuses_B_and_E_exactly_and_rejects_another_subset(self):
        catalog, scope = scope_fixture()
        base = set(scope['variants']['A'])
        self.assertEqual(scope['variants']['F'], scope['variants']['B'] + [i for i in scope['variants']['E'] if i not in base])
        other = next(i for i in scope['variants']['C'] if i not in scope['variants']['F'])
        scope['variants']['F'][-1] = other
        with self.assertRaisesRegex(ValueError, 'exact ordered'):
            ex.audit_scope(catalog, scope, 'fastfood')

    def test_held_out_parent_derivatives_removed(self):
        catalog, scope = scope_fixture()
        by_id = {r["source_id"]: r for r in catalog}
        self.assertTrue(all(by_id[i].get("parent_source_id") not in scope["evaluation"] for i in scope["variants"]["D"]))
        self.assertEqual(scope["audit"]["excluded_synthetic"], 4)

    def test_injected_derivative_detected(self):
        catalog, scope = scope_fixture()
        scope["variants"]["C"].append("s6_synonym_replacement")
        scope["variants"]["D"].append("s6_synonym_replacement")
        with self.assertRaises(ValueError):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_wrong_group_inheritance_detected(self):
        catalog, scope = scope_fixture()
        next(r for r in catalog if r["source_id"] == "s0_synonym_replacement")["group_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "inherited"):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_wrong_label_inheritance_detected(self):
        catalog, scope = scope_fixture()
        next(r for r in catalog if r["source_id"] == "s0_synonym_replacement")["label"] = 1
        with self.assertRaisesRegex(ValueError, "inherited"):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_missing_control_detected(self):
        catalog, scope = scope_fixture()
        scope["variants"]["E"].pop()
        with self.assertRaisesRegex(ValueError, "volume"):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_duplicate_training_detected(self):
        catalog, scope = scope_fixture()
        scope["variants"]["A"].append("r0")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_non_real_evaluation_rejected(self):
        catalog, scope = scope_fixture()
        scope["evaluation"].append("h0")
        with self.assertRaisesRegex(ValueError, "non-real"):
            ex.audit_scope(catalog, scope, "fastfood")

    def test_manual_linked_to_evaluation_is_excluded(self):
        original, manual, synthetic = fixture()
        manual[0]["group_id"] = original[6]["group_id"]
        ex.assign_groups(original, manual, "fastfood")
        for row in synthetic:
            row["cv_group_id"] = next(r["cv_group_id"] for r in original if r["source_id"] == row["parent_source_id"])
        scope = ex.make_scope(original + manual + synthetic, original[:6], original[6:8], original[8:],
                              (0, 1), ("synonym_replacement", "llm_paraphrasing"), 42, "fastfood")
        self.assertEqual(scope["audit"]["H"], 1)
        self.assertEqual(scope["audit"]["S_control"], 1)
        self.assertNotIn("h0", scope["variants"]["B"])

    def test_group_closure_joins_user_and_related_images(self):
        rows = [dict(source_id=f"x{i}", group_id=g, user_id=u) for i, (g, u) in enumerate((("a", "u1"), ("b", "u1"), ("b", "u2")))]
        ex.assign_groups(rows, [], "hagrid")
        self.assertEqual(len({r["cv_group_id"] for r in rows}), 1)

    def test_normalized_manual_duplicate_inherits_group(self):
        rows = [dict(source_id="r", group_id="g", text="Привет, Ёж! " )]
        manual = [dict(source_id="h", group_id="h", text="привет еж")]
        ex.assign_groups(rows, manual, "fastfood")
        self.assertEqual(rows[0]["cv_group_id"], manual[0]["cv_group_id"])

class YoloTests(unittest.TestCase):
    def test_top_left_converts_to_center(self):
        self.assertTrue(np.allclose(ex.xywh_to_yolo([0.1, 0.2, 0.4, 0.6]), [0.3, 0.5, 0.4, 0.6]))

    def test_invalid_boxes_rejected(self):
        for box in ([0, 0, 0, 1], [-0.1, 0, 0.2, 0.2], [0.9, 0, 0.2, 0.2], [0, 0, float("nan"), 0.2]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                ex.xywh_to_yolo(box)

    def test_class_ids_and_written_format(self):
        self.assertEqual(ex.CLASSES, ("like", "dislike", "palm", "fist"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "label.txt"
            ex.write_yolo_label(path, {"yolo_boxes": [[0, 0.5, 0.5, 0.2, 0.3], [3, 0.2, 0.2, 0.1, 0.1]]})
            lines = path.read_text().splitlines()
            self.assertEqual([line.split()[0] for line in lines], ["0", "3"])
            self.assertTrue(all(len(line.split()) == 5 for line in lines))

class SavedSplitsTests(unittest.TestCase):
    def test_saved_groups_and_parents_do_not_leak(self):
        for ds in ['fastfood','hagrid']:
            frame=result_table(ds,'split_manifest').fillna('');base=frame[frame.source.eq('original')]
            groups=[set(part.cv_group_id) for _,part in base.groupby('split')]
            self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
            by_id=frame.set_index('source_id')
            for r in frame[frame.source.eq('synthetic')].itertuples():
                parent=by_id.loc[r.parent_source_id]
                self.assertEqual(parent['split'],'train');self.assertEqual(r.cv_group_id,parent.cv_group_id)
                self.assertEqual(r.label,parent.label);self.assertEqual(r.fold,parent.fold)

    def test_equal_volume_and_five_folds(self):
        for ds in ['fastfood','hagrid']:
            design=read(ROOT/f'results/{ds}/metadata/design.json')
            self.assertEqual(design['final']['train']['B'],design['final']['train']['E'])
            self.assertEqual(len(design['folds']),5)
            self.assertTrue(all(f['B']==f['E'] for f in design['folds']))
