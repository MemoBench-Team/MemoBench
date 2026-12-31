"""Numerical and CSV regressions. Inference models are mocked, with no downloads."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "evaluation"), *sys.path]):
    import run_eval
    from automated.metrics import camera_controllability as camera
    from automated.metrics import visual_quality as visual


def poses(degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    seq = np.stack([np.eye(4), np.eye(4)])
    seq[1, :2, :2] = [[c, -s], [s, c]]
    return seq


class EvaluationTest(unittest.TestCase):
    def camera_score(self, gt, estimate):
        with patch.object(camera, "_estimate_poses_mapanything", return_value=poses(estimate)):
            return camera.camera_controllability_score(SimpleNamespace(num_frames=2),
                                                        poses(gt), np.eye(3))

    def test_camera_precision_and_missing(self):
        result = self.camera_score(38.56721, 26.123)
        ate, net = result["ate_rot_deg"], result["total_gt_rotation_deg"]
        self.assertEqual(net, 38.567)
        self.assertAlmostEqual(ate, round((38.56721 - 26.123) / np.sqrt(2), 3))
        values = [result["camera_controllability"], None]
        table = run_eval._compute_composite(pd.DataFrame({"CameraControllability": values}))
        for col in ("CameraControllability", "CameraControllability_pct"):
            self.assertAlmostEqual(table[col][0], 100 * (1 - ate / net), places=10)
            self.assertTrue(pd.isna(table[col][1]))

    def test_denominator_floor_and_invalid_estimate(self):
        result = self.camera_score(2, 10)
        self.assertAlmostEqual(result["camera_controllability"], 1 - result["ate_rot_deg"] / 10)
        self.assertEqual(self.camera_score(0, 60)["camera_controllability"], 0)
        self.assertIsNone(self.camera_score(25, np.nan)["camera_controllability"])

    def test_explicit_backend(self):
        frames = SimpleNamespace(num_frames=1, get=lambda i: np.zeros((8, 8, 3), np.uint8),
                                 iter_indices=lambda *args: [0])
        with patch.object(visual, "_load_iqa") as auto:
            self.assertEqual(visual.image_quality_score(frames, backend="laplacian",
                                                       return_backend=True), (0.0, "laplacian"))
            auto.assert_not_called()
            auto.return_value = (None, "cpu", "laplacian")
            self.assertEqual(visual.image_quality_score(frames), 0.0)

    def test_image_reward_sampling(self):
        indices = []
        def get(i):
            indices.append(i)
            return np.zeros((8, 8, 3), np.uint8)

        frames = SimpleNamespace(num_frames=99, get=get)
        model = SimpleNamespace(score=lambda *args: [0.0])
        with patch.object(visual, "_load_image_reward", return_value=(model, "cpu")):
            self.assertIsNone(visual.image_reward_score(frames, ""))
            self.assertEqual(visual.image_reward_score(frames, "trees", n_sample=5), 0.5)
        self.assertEqual(indices, [0, 24, 49, 73, 98])

    def test_csv_without_prompts_or_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model" / "eval_real.csv"
            args = ["run_eval.py", "--mode", "real", "--out_csv", str(dest),
                    "--iqa-backend", "laplacian"]
            row = dict(id="001", scene="real", data_type="real", ImageRewardScore=None,
                       CameraControllability=None, ImageQualityBackend="laplacian")
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), \
                    patch.object(run_eval, "discover_clips_real", return_value=[row]), \
                    patch.object(run_eval, "_eval_clip", return_value=row) as score:
                run_eval.main()
            self.assertEqual(score.call_args.kwargs["iqa_backend"], "laplacian")
            df = pd.read_csv(dest)
            self.assertEqual(df.loc[0, "protocol"], "v7")
            self.assertTrue(df[["ImageRewardScore_pct", "CameraControllability_pct"]].isna().all().all())
