import os
from pathlib import Path
import unittest
import torch
from model.FSCA import build_align_sets, get_model, parse_args
from utils.utils import getDatasetInfo

ROOT = Path(__file__).resolve().parents[1]


class FSCATests(unittest.TestCase):
    def setUp(self):
        os.chdir(ROOT)

    def test_random_sampling_and_empty_pool(self):
        source = torch.arange(48, dtype=torch.float32).reshape(12, 4)
        target = torch.arange(80, 160, dtype=torch.float32).reshape(20, 4)
        labels = torch.arange(12) % 3
        scores = torch.ones(20, 3)
        mask = torch.arange(20) < 7
        torch.manual_seed(4)
        s, t = build_align_sets(1, source, labels, target, scores, mask, N=5)
        self.assertEqual(s.shape, (5, 4))
        self.assertEqual(t.shape, (5, 4))
        self.assertEqual(len(torch.unique(t, dim=0)), 5)
        self.assertTrue(
            all(any(torch.equal(row, allowed) for allowed in target[mask]) for row in t)
        )
        self.assertTrue(
            all(
                any(torch.equal(row, selected) for selected in s)
                for row in source[labels == 1]
            )
        )
        _, empty = build_align_sets(
            1, source, labels, target, scores, torch.zeros(20, dtype=torch.bool), N=5
        )
        self.assertEqual(empty.shape, (0, 4))

    def test_quantile_update_and_rejection_boundary(self):
        args = parse_args(["--device", "-1"])
        model = get_model(
            args,
            getDatasetInfo(args.source_dataset),
            getDatasetInfo(args.target_dataset),
        )
        values = torch.tensor([0.1, 0.2, 0.4, 0.8, 0.9])
        expected = float(torch.quantile(values, 0.6))
        model._update_dynamic_threshold(values)
        self.assertEqual(model.get_decision_threshold(), expected)
        model._update_dynamic_threshold(torch.ones(5))
        self.assertEqual(
            model.get_decision_threshold(), 0.9 * expected + (1.0 - 0.9) * 0.95
        )
        model.dynamic_threshold = 0.5
        scores = torch.tensor([[0.5] + [0.1] * 6, [0.49] * 7])
        gate, _ = model._get_align_gate_mask(scores)
        prediction, _, unknown = model._predict_open_set(None, scores)
        self.assertEqual(gate.tolist(), [False, False])
        self.assertEqual(unknown.tolist(), [False, True])
        self.assertEqual(prediction.tolist(), [0, 7])

    def test_manuscript_defaults(self):
        for source, target, batch in [
            ("Houston13_7gt", "Houston18_OS", 32),
            ("HyRank_source", "HyRank_target", 128),
            ("PaviaU_7gt", "PaviaC_OS", 32),
        ]:
            args = parse_args(["--source_dataset", source, "--target_dataset", target])
            self.assertEqual(args.batch, batch)
            self.assertEqual(args.threshold_quantile, 0.6)
            self.assertEqual(args.threshold_mode, "adaptive_quantile")
            self.assertEqual(args.target_sampling_mode, "random")
            self.assertEqual(args.inject_source_positive, "False")
            self.assertEqual(args.seed, 1)


if __name__ == "__main__":
    unittest.main()
