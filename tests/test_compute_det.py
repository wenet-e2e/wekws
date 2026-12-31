import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class TestDet(unittest.TestCase):

    def run_det(self, step):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            labels = folder / 'labels'
            scores = folder / 'scores'
            stats = folder / 'stats'
            records = [{
                'key': 'positive',
                'txt': 'WAKE',
                'duration': 1
            }, {
                'key': 'negative',
                'txt': 'other',
                'duration': 3600
            }]
            labels.write_text('\n'.join(map(json.dumps, records)),
                              encoding='utf8')
            scores.write_text('positive WAKE 0.30\nnegative WAKE 0.30\n',
                              encoding='utf8')
            script = Path(__file__).parents[1] / 'wekws/bin/compute_det.py'
            cmd = [
                sys.executable,
                str(script), '--test_data',
                str(labels), '--score_file',
                str(scores), '--keyword', 'WAKE', '--stats_file',
                str(stats), '--step', step
            ]
            subprocess.run(cmd, check=True)
            return [
                tuple(map(float, line.split()))
                for line in stats.read_text(encoding='utf8').splitlines()
            ]

    def test_scores_equal_to_threshold_trigger(self):
        rows = self.run_det('0.01')
        self.assertEqual(rows[30], (0.3, 1.0, 0.0))
        self.assertEqual(rows[31], (0.31, 0.000001, 1.0))

    def test_endpoint(self):
        self.assertEqual(len(self.run_det('0.01')), 101)
        self.assertEqual([r[0] for r in self.run_det('0.3')],
                         [0.0, 0.3, 0.6, 0.9])
