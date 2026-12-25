"""Check event alignment, ignored frames and VAP joint vs marginal decisions."""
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

    def test_activity(self):
        batch = dict(vad_labels=torch.tensor([[[1, 0, IGNORE], [0, 1, 1]]]),
                     floor_labels=torch.tensor([[[0, IGNORE, IGNORE], [IGNORE, 1, IGNORE]]]),
                     vap_labels=torch.tensor([[128, IGNORE, 0]]))
        # Code 0 wins the joint argmax, but codes 128 and 129 imply P(A0)=0.6.
        vap = torch.zeros(1, 3, 256)
        vap[0, 0, [0, 128, 129]] = torch.tensor([.4, .3, .3])
        out = dict(lengths=torch.tensor([2]), vap_logits=vap.log(),
                   vad_logits=torch.tensor([[[1., 1., 1.], [-1., -1., -1.]]]),
                   floor_logits=torch.tensor([[[[2., 0.]]*3, [[0., 2.]]*3]]))
        metrics = DualMetrics()
        metrics.score_frames(batch, 0, out)
        result = metrics.summary()
        self.assertEqual(result["vad"]["f1_percent"], 50)
        self.assertEqual(result["floor"]["accuracy_percent"], 100)
        self.assertEqual(result["vap"]["frames"], 1)
        self.assertEqual(result["vap"]["joint_accuracy_percent"], 0)
        self.assertEqual(result["vap"]["f1_percent"], 100)
        self.assertEqual(result["vap"]["by_lane"]["A"]["0-200ms"]["TP"], 1)
        self.assertIsNone(DualMetrics().summary()["floor"]["accuracy_percent"])
