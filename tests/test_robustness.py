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
from scripts.common import ROOT, result_table
from scripts.fastfood.evaluate import distort
from scripts.hagrid.evaluate import distort_image
from scripts.metrics import degradation

class RobustnessTests(unittest.TestCase):
    def test_text_changes_are_seeded_and_order_independent(self):
        text='Не люблю холодную еду, но люблю быстрый сервис.'
        for op,fraction in [('character_typo',.3),('token_deletion',.2)]:
            a=distort(text,'id',op,fraction,42)
            self.assertEqual(a,distort(text,'id',op,fraction,42));self.assertNotEqual(a,text)
            self.assertEqual(text,'Не люблю холодную еду, но люблю быстрый сервис.')

    def test_deletion_has_exact_rounded_count(self):
        text='один два три четыре пять шесть семь восемь девять десять'
        self.assertEqual(len(distort(text,'id','token_deletion',.2,42).split()),8)

    def test_typo_counts_keyboard_letters_not_spaces_or_digits(self):
        text='абвг дееёжз 123 !'
        changed=distort(text,'id','character_typo',.5,42)
        self.assertEqual(sum(a!=b for a,b in zip(text,changed)),round(10*.5))
        self.assertEqual(changed[-6:],text[-6:])

    def test_image_changes_are_paired_without_mutation(self):
        image=Image.new('RGB',(20,20),(70,100,150));before=np.asarray(image).copy()
        for spec in [{'gaussian_noise_std_0_1':.05},{'brightness_factor':.8},{'jpeg_quality':50}]:
            a=distort_image(image,'id',spec);b=distort_image(image,'id',spec)
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(image,before)
        self.assertNotEqual(distort_image(image,'id',{'brightness_factor':.8}).getpixel((0,0)),image.getpixel((0,0)))

    def test_saved_absolute_and_relative_drops(self):
        for ds,metric in [('fastfood','f1_macro'),('hagrid','map50_95')]:
            rows=result_table(ds,'robustness');clean=rows[rows.condition.eq('clean')].set_index('variant')[metric]
            for r in rows.to_dict('records'):
                drop=degradation(clean.loc[r['variant']],r[metric])
                self.assertAlmostEqual(drop['absolute_drop_pp'],r['absolute_drop_pp'],places=12)
                self.assertAlmostEqual(drop['relative_drop_percent'],r['relative_drop_percent'],places=12)

    def test_real_improvement_is_not_clipped_to_zero(self):
        rows=result_table('fastfood','robustness')
        r=rows[rows.variant.eq('D') & rows.condition.eq('token_deletion_0.05')].iloc[0]
        self.assertLess(r.absolute_drop_pp,0)


class RepeatProtocolTests(unittest.TestCase):
    def test_frozen_image_profiles_and_single_jpeg_encoding(self):
        from scripts.hagrid.evaluate import condition_profile, corrupt
        from scripts.hagrid.train import configuration
        from io import BytesIO
        profiles=condition_profile(configuration()['robustness'])
        self.assertEqual([x[0] for x in profiles],['clean','gaussian_0.02','gaussian_0.05',
                         'brightness_0.8','brightness_1.2','jpeg_50','jpeg_75'])
        pixels=np.random.default_rng(42).integers(0,256,(32,32,3),dtype=np.uint8)
        image=Image.fromarray(pixels)
        changed=corrupt(image,'id',{'jpeg_quality':50})
        np.testing.assert_array_equal(changed,pixels)
        buffer=BytesIO();changed.save(buffer,format='JPEG',quality=50);buffer.seek(0)
        np.testing.assert_array_equal(distort_image(image,'id',{'jpeg_quality':50}),Image.open(buffer).convert('RGB'))

    def test_repeated_outputs_cannot_point_at_frozen_research(self):
        from scripts.common import new_run_directory
        for folder in ['results/new','data/new','.local/fastfood_main/new',
                       '.local/hagrid_main_import/new','.local/fastfood_synthetic_quality/new',
                       '.local/hagrid_synthetic_quality/new','.local/transfer/new']:
            with self.subTest(folder=folder),self.assertRaises(ValueError):new_run_directory(ROOT/folder)

    def test_graph_legend_and_footer_do_not_overlap(self):
        import matplotlib.pyplot as plt
        from scripts.visualization import plot_comparison
        figures=[];close=plt.close
        with tempfile.TemporaryDirectory() as d:
            try:
                with patch.object(plt,'close',side_effect=lambda fig:figures.append(fig) if hasattr(fig,'canvas') else None):
                    plot_comparison(output=Path(d))
                for fig in [figures[0],figures[5]]:
                    fig.canvas.draw();renderer=fig.canvas.get_renderer()
                    legend=fig.legends[0].get_window_extent(renderer)
                    note=fig.texts[-1].get_window_extent(renderer)
                    self.assertLess(note.y1,legend.y0)
                    self.assertGreater(note.y0,0)
                    for ax in fig.axes:
                        self.assertGreater(ax.get_tightbbox(renderer).y0,legend.y1)
            finally:
                for fig in figures:close(fig)
