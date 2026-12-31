"""Check v7 timing and pooled ORS without downloading SAM-3 or video data."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import compute_ors as ors
from evaluation.phases import REFERENCE_FRAMES, map_keyframes


class PhaseMappingTest(unittest.TestCase):
    def test_reference_counts_and_examples(self):
        self.assertEqual(len(REFERENCE_FRAMES), 360)
        self.assertEqual(sum(i.isdigit() for i in REFERENCE_FRAMES), 164)
        self.assertEqual(map_keyframes(50, 153, REFERENCE_FRAMES["Barnyard_001"], 81), (14, 43))
        self.assertEqual(map_keyframes(52, 114, REFERENCE_FRAMES["001"], 81), (24, 52))
        # Division must precede multiplication for this rounding edge case.
        self.assertEqual(map_keyframes(64, 165, REFERENCE_FRAMES["Nordic_003"], 99), (23, 61))

    def test_clamping(self):
        self.assertEqual(map_keyframes(0, 1, 400, 64), (2, 4))
        self.assertEqual(map_keyframes(398, 399, 400, 64), (60, 63))
        with self.assertRaises(ValueError):
            map_keyframes(0, 1, 400, 5)


class OrsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(output_dir=tmp.name, skip_existing=False)
        self.csv_path = Path(tmp.name) / "Test" / "ors_scores.csv"
        self.csv_path.parent.mkdir()
        config = {"Test": {"synthetic": [], "real": []}}
        for mock in [patch.dict(ors.MODEL_CONFIGS, config),
                     patch.object(ors, "tqdm", lambda rows, **kwargs: rows)]:
            mock.start()
            self.addCleanup(mock.stop)

    def evaluate(self):
        syn = {"Barnyard_001": {"prompt": "", "subject": "tractor"}}
        real = {"001": {"subject": "object"}}
        log = io.StringIO()
        with redirect_stdout(log):
            ors.run_model("Test", None, syn, real,
                          {"Barnyard_001": {"h_start": 50, "r_start": 153}},
                          {"001": {"h_start": 52, "r_start": 114}}, self.args)
        return log.getvalue()

    def test_sampling_and_resume(self):
        frames = list(range(81))
        with (patch.object(ors, "find_gen_frames", return_value=frames) as syn,
              patch.object(ors, "find_gen_frames_real", return_value=[]) as real,
              patch.object(ors.cv2, "imread", side_effect=lambda i: i),
              patch.object(ors, "run_sam3_on_frame") as detect):
            detect.return_value = True, 0.2
            self.evaluate()
            self.assertEqual([c.args[1] for c in detect.call_args_list], [80])

            syn.reset_mock()
            detect.reset_mock()
            self.args.skip_existing = True
            real.return_value = frames
            detect.return_value = True, 0.8
            log = self.evaluate()
            syn.assert_not_called()
            self.assertEqual([c.args[1] for c in detect.call_args_list], frames[52:])
            self.assertIn("0.5000  (2 clips)", log)  # two clips, not 30 frame votes
            with self.csv_path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["r_start"], r["n_r_frames"]) for r in rows],
                             [("80", "1"), ("52", "29")])
            self.assertTrue(all(r["protocol"] == "v7" for r in rows))

    def test_resume_rejects_legacy_scores(self):
        self.args.skip_existing = True
        for csv_text in ["clip_id,ors\n001,0.35\n", "clip_id,ors,protocol\n001,0.35,v6\n"]:
            self.csv_path.write_text(csv_text)
            with self.assertRaisesRegex(ValueError, "output-dir"):
                self.evaluate()
            self.assertEqual(self.csv_path.read_text(), csv_text)

    def test_bad_frames_are_not_detections(self):
        self.assertIsNone(ors.compute_ors_for_clip(None, [None], 0, "target", is_bgr_arrays=True))

    def test_non_detections_are_zero(self):
        with patch.object(ors, "run_sam3_on_frame", side_effect=[(True, 0.6), (False, 0)]):
            scores = ors.compute_ors_for_clip(None, [1, 2], 0, "target", is_bgr_arrays=True)
        self.assertEqual(scores["ors"], 0.3)
        self.assertEqual(scores["n_detected"], 1)


if __name__ == "__main__":
    unittest.main()
