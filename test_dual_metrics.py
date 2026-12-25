"""Check event alignment and ignored frames."""
import unittest

import torch

from dual_metrics import DualMetrics, FrameScores, IGNORE, split_tags


class TestDualMetrics(unittest.TestCase):
    def test_turn_alignment(self):
        metrics = DualMetrics()
        for ref, hyp in [("好<complete><wait>", "好<complete><incomplete>"),
                         ("<backchannel>", ""), ("", "<wait>")]:
            batch = dict(lane_text=[ref, ""], asr_valid=torch.tensor([[True, False]]))
            plain, turns = split_tags(hyp)
            result = dict(lanes=[dict(plain_text=plain, turns=turns), dict(plain_text="", turns=[])])
            metrics.score_transcript(batch, 0, dict(result, final=False), True)
            metrics.score_transcript(batch, 0, dict(result, final=True), True)
        summary = metrics.summary()
        self.assertEqual(summary["reference_tags"], 3)
        self.assertEqual(summary["tag_errors"], 3)
        self.assertEqual(summary["turn"]["micro_f1_percent"], 100 / 3)
        self.assertEqual(summary["turn"]["per_class"]["complete"]["f1_percent"], 100)
        self.assertEqual(summary["turn"]["per_class"]["wait"]["f1_percent"], 0)

    def test_floor(self):
        # The last label lies past the valid length and must not be scored.
        batch = dict(floor_labels=torch.tensor([[[0, IGNORE, 1], [IGNORE, 1, IGNORE]]]))
        out = dict(lengths=torch.tensor([2]),
                   floor_logits=torch.tensor([[[[2., 0.]]*3, [[0., 2.]]*3]]))
        metrics = DualMetrics()
        metrics.score_frames(batch, 0, out)
        result = metrics.summary()
        self.assertEqual(result["floor"]["accuracy_percent"], 100)
        self.assertEqual(result["floor"]["events"], 2)
        self.assertIsNone(DualMetrics().summary()["floor"]["accuracy_percent"])
