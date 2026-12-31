"""Run from the MemoBench repository root with Python, pandas, and numpy.
Checks the local CLI using temporary CSVs. No model weights required.
"""
from pathlib import Path
import csv
import io
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'leaderboard' / 'leaderboard.py'

class LeaderboardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for d in ['outputs/MyModel', 'ors_results/MyModel']:
            (self.root / d).mkdir(parents=True)
        (self.root/'ors_results/MyModel/ors_scores.csv').write_text(
            'data_type,clip_id,ors\nsynthetic,ABC_001,0.2\nreal,001,0.6\n')
        # run_eval._compute_composite exports CameraControllability as percentages.
        (self.root/'outputs/MyModel/eval_both.csv').write_text(
            'data_type,id,MotionSmoothness,CameraControllability,CameraControllability_pct,ImageRewardScore_pct\n'
            'synthetic,ABC_001,20,0.4,0.4,23\nreal,001,80,0.6,0.6,91\n')

    def row(self, split, *options):
        cli = [sys.executable, '-B', str(SCRIPT), '--eval-dir', 'outputs/',
               '--ors-dir', 'ors_results/', '--format', 'csv', '--subset', split, *options]
        out = subprocess.run(cli, cwd=self.root, text=True, capture_output=True, check=True)
        rows = list(csv.DictReader(io.StringIO(out.stdout)))
        self.assertEqual(len(rows),1)
        return {k: float(v) for k,v in rows[0].items() if k!='Model' and v}

    def test_model_directory_and_pooled_ors(self):
        row = self.row('all')
        self.assertEqual((row['MotionSmoothness'],row['ORS']), (50,40))

    def test_uneven_split_sizes(self):
        with (self.root / 'ors_results/MyModel/ors_scores.csv').open('a') as f:
            f.write('real,002,0.1\n')
        self.assertAlmostEqual(self.row('all')['ORS'], 30)

    def test_mixed_protocol_warning(self):
        path = self.root / 'ors_results/MyModel/ors_scores.csv'
        path.write_text('data_type,clip_id,ors,protocol\nreal,001,0.6,v7\n')
        cli = [sys.executable, '-B', str(SCRIPT), '--eval-dir', 'outputs/',
               '--ors-dir', 'ors_results/', '--format', 'csv']
        out = subprocess.run(cli, cwd=self.root, text=True, capture_output=True, check=True)
        self.assertIn('mixed evaluation protocols', out.stderr)
        self.assertTrue(out.stdout.startswith('Model,'))

    def test_model_aliases(self):
        (self.root / 'outputs/MyModel').rename(self.root / 'outputs/worldplay')
        (self.root / 'ors_results/MyModel').rename(self.root / 'ors_results/HunyuanWorldPlay')
        self.assertAlmostEqual(self.row('all')['ORS'], 40)

    def test_split_filter(self):
        for split, expected in [('real', (80,60)),('synthetic',(20,20))]:
            with self.subTest(split=split):
                r = self.row(split)
                self.assertEqual((r['MotionSmoothness'],r['ORS']), expected)

    def test_synthetic_image_reward(self):
        self.assertEqual(self.row('all')['ImageRewardScore'], 23)
        self.assertNotIn('ImageRewardScore', self.row('real'))

    def test_explicit_fractional_camera_scale(self):
        result = self.row('all', '--camctrl-scale', 'fraction')
        self.assertAlmostEqual(result['CameraControllability'], 50)

    def test_small_percentage(self):
        self.assertAlmostEqual(self.row('all')['CameraControllability'],0.5)

if __name__ == '__main__':
    unittest.main()
