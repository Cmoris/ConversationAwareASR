"""V3 path separation, gated decoding and event supervision."""
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import torch

import dual_channel_asr_train as train
import dual_decode
from data.dual_channel_datamodule import DualAsrFbankDataModule
from data.tokenizer import Tokenizer
from dataprocessing.preparedata import prepare_dataset
from model.dual_stream import StreamRecognition
from model.turn_events import PrefixEvents
from test_dual_decode import small_model


class TestV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(31)
        _, p = small_model("zapformer", strict=True)
        cls.sp = Tokenizer.load(p.lang, p.lang_type)
        p.update(batch_idx_train=1500, warm_step=2000, subsampling_factor=4,
                 interaction_left_context=5)
        cls.params = p

    def test_validation_uses_fixed_weights_and_encoder_lengths(self):
        p = train.AttributeDict(self.params.copy())
        model = train.get_model(p).eval()
        batch = dict(inputs=torch.randn(1, 2, 67, 80), input_lens=torch.tensor([67]),
                     asr_valid=torch.tensor([[True, False]]), lane_text=["好<complete>", ""])
        p.batch_idx_train = 1
        early, info = train.compute_loss(p, model, self.sp, batch, is_training=False)
        p.batch_idx_train = p.warm_step
        late, _ = train.compute_loss(p, model, self.sp, batch, is_training=False)
        torch.testing.assert_close(early, late)
        self.assertEqual(info["frames"], 15)
        self.assertAlmostEqual(info["loss"], p.simple_loss_scale * info["simple_loss"]
                               + info["pruned_loss"] + p.ctc_loss_scale * info["ctc_loss"], places=3)

    def test_silence_and_masked_segments(self):
        model = train.get_model(self.params)
        batch = dict(inputs=torch.randn(1, 2, 67, 80), input_lens=torch.tensor([67]),
                     asr_valid=torch.tensor([[False, False]]), lane_text=["", ""],
                     floor_labels=torch.zeros(1, 2, 15, dtype=torch.long))
        loss, info = train.compute_loss(self.params, model, self.sp, batch, is_training=True)
        self.assertEqual(info["asr_count"], 0)
        self.assertEqual(info["pruned_loss"], 0.)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertIsNone(model.joiner.output_linear.weight.grad)
        batch["asr_valid"][0, 1] = True
        loss, info = train.compute_loss(self.params, model, self.sp, batch, is_training=True)
        self.assertEqual(info["asr_count"], 1)
        self.assertGreater(info["pruned_loss"], 0.)
        self.assertTrue(loss.isfinite())

    def test_gradients(self):
        model = train.get_model(self.params)
        labels = torch.full((1, 2, 15), -100)
        labels[0, :, 4] = torch.tensor([0, 1])
        batch = dict(inputs=torch.randn(1, 2, 67, 80), input_lens=torch.tensor([67]),
                     asr_valid=torch.tensor([[True, False]]), floor_labels=labels,
                     lane_text=["好<seg>啊<complete>", ""])
        loss, info = train.compute_loss(self.params, model, self.sp, batch, is_training=True)
        self.assertTrue(loss.isfinite())
        self.assertEqual(info["asr_count"], 1)
        loss.backward()
        for head in (model.event_gate, model.event_prefix, model.turn_head, model.floor_head,
                     model.joiner.output_linear, model.ctc_output[1]):
            self.assertTrue(head.weight.grad.isfinite().all())
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)

    @torch.inference_mode()
    def test_paths_and_cache(self):
        model = train.get_model(self.params).eval()
        x = torch.randn(1, 2, 19, 96)
        lengths = torch.tensor([19])
        out = model.forward_dialogue(x, lengths)
        swapped = model.forward_dialogue(x.flip(1), lengths)
        state, packets = None, []
        for part in x.split([3, 6, 2, 8], dim=2):
            packet, state = model.stream_dialogue(part, state)
            packets.append(packet)
        for key in ("encoder_out", "event", "floor_logits"):
            torch.testing.assert_close(torch.cat([p[key] for p in packets], 2), out[key],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(swapped[key], out[key].flip(1), atol=1e-5, rtol=1e-5)
        changed = x.clone()
        changed[:, 1] *= -1
        other = model.forward_dialogue(changed, lengths)
        torch.testing.assert_close(out["encoder_out"][:, 0], other["encoder_out"][:, 0])
        self.assertFalse(torch.allclose(out["event"][:, 0], other["event"][:, 0]))
        logits = torch.randn(1, 2, 19, 5000)
        scores = model.token_scores(logits, out["event"])
        torch.testing.assert_close(scores.exp().sum(-1), torch.ones_like(scores[..., 0]))
        torch.testing.assert_close(scores[..., 10] - scores[..., 0],
                                   logits[..., 10] - logits[..., 0], atol=2e-6, rtol=1e-5)
        self.assertEqual(scores[..., self.params.segment_id].exp().sum().item(), 0)

    @torch.inference_mode()
    def test_search(self):
        model = train.get_model(self.params).eval()
        model.event_gate.weight.zero_()
        model.event_gate.bias.fill_(20)
        model.turn_head.weight.zero_()
        model.turn_head.bias.zero_()
        model.turn_head.bias[1] = 20
        x = torch.randn(1, 2, 6, 96)
        out = model.forward_dialogue(x, torch.tensor([6]))
        for method in ("greedy_search", "ctc", "modified_beam_search"):
            args = SimpleNamespace(decoding_method=method, beam=2)
            result, = dual_decode.recognize(model, self.sp, self.params, args, out)
            self.assertEqual(result["events"][0]["turn_state"], "complete")
            if method == "modified_beam_search":
                continue
            stream = StreamRecognition(model, self.sp, method, 0, 117.5)
            events = []
            for i, packet in enumerate(x.split(3, dim=2)):
                stream.advance(packet, 200 + i * 120)
                events.extend(stream.commit(200 + i * 120)["events"])
            self.assertEqual(len(events), len(result["events"]))
            self.assertEqual(len(events), 2)
            self.assertEqual([e["event_id"] for e in events], list(range(1, len(events)+1)))

    @torch.inference_mode()
    def test_zipformer_and_wav(self):
        for raw in (True, False):
            _, p = small_model("zipformer", raw=raw)
            model = train.get_model(p).eval()
            x = torch.randn(1, 2, 9600) if raw else torch.randn(1, 2, 64, 80)
            out = model.encode_for_inference(x, torch.tensor([x.size(2)]))
            self.assertIn("floor_logits", out)
            result, = dual_decode.recognize(
                model, self.sp, p, SimpleNamespace(decoding_method="greedy_search", beam=2), out)
            self.assertIn("events", result)

    def test_cr_ctc_joint(self):
        p = train.AttributeDict(self.params.copy())
        p.update(use_cr_ctc=True, cr_loss_scale=0.2)
        model = train.get_model(p)
        labels = torch.full((2, 2, 15), -100)
        labels[:, :, 3] = torch.tensor([0, 1])
        batch = dict(inputs=torch.randn(2, 2, 67, 80), input_lens=torch.tensor([67, 51]),
                     cr_inputs=torch.randn(2, 2, 67, 80), floor_labels=labels,
                     asr_valid=torch.tensor([[True, False], [True, True]]),
                     lane_text=["好<complete>", "", "啊", ""])
        loss, info = train.compute_loss(p, model, self.sp, batch, is_training=True)
        self.assertEqual(info["asr_count"], 3)
        self.assertGreater(info["cr_loss"], 0.)
        loss.backward()
        self.assertTrue(model.ctc_output[1].weight.grad.isfinite().all())
        model.eval()
        _, valid = train.compute_loss(p, model, self.sp, batch, is_training=False)
        self.assertNotIn("cr_loss", valid)
        self.assertEqual(valid["asr_count"], 3)

    def test_cr_ctc_padding(self):
        model = train.get_model(self.params).eval()
        x = torch.randn(2, 5, 96)
        event = torch.randn_like(x)
        lengths = torch.tensor([5, 3, 5, 3])
        other = x.clone()
        other[1, 3:] *= -1
        targets = torch.tensor([3, 4, 3, 4])
        _, cr = model.forward_ctc(torch.cat((x, other)), lengths, targets,
                                  torch.ones(4, dtype=torch.long), event.repeat(2, 1, 1), True)
        self.assertAlmostEqual(cr.item(), 0., places=5)

    def test_ctc_only(self):
        p = train.AttributeDict(self.params.copy())
        p.update(use_transducer=False, use_ctc=True, ctc_loss_scale=1.)
        model = train.get_model(p)
        batch = dict(inputs=torch.randn(1, 2, 67, 80), input_lens=torch.tensor([67]),
                     asr_valid=torch.tensor([[True, True]]), lane_text=["好<complete>", ""])
        loss, _ = train.compute_loss(p, model, self.sp, batch, is_training=True)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertGreater(model.event_gate.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.turn_head.weight.grad.abs().sum().item(), 0)

    def test_conflict_and_open_text(self):
        tracker = PrefixEvents(self.sp)
        probs = [[.9, .1], [.8, .2]]
        _, complete, incomplete, wait = self.params.turn_ids
        token = self.sp.piece_to_id("好")
        tracker.observe_turns(120, [token, token], probs, 160, 0)
        self.assertEqual(tracker.commit(160), [])
        tracker.observe_turns(160, [incomplete, wait], probs, 160, 1)
        events = tracker.commit(160)
        self.assertEqual([e["asr_delta"] for e in events], ["好", "好"])
        self.assertTrue(all(e["floor_conflict"] and e["floor_holder"] is None for e in events))
        tracker.observe_turns(200, [incomplete, None], probs, 240, 2)
        self.assertEqual(tracker.commit(240), [])
        tracker.observe_turns(240, [None, token], probs, 240, 3)
        tracker.observe_turns(280, [incomplete, None], probs, 320, 4)
        event, = tracker.commit(320)
        self.assertEqual(event["floor_holder"], "A")
        self.assertEqual(event["asr_delta"], "")
        tracker.observe_turns(320, [None, complete], probs, 320, 5)
        event, = tracker.commit(320)
        self.assertEqual(event["asr_delta"], "好")
        self.assertEqual(event["floor_holder"], "B")

    def test_annotation_to_training_batch(self):
        """Raw WAV/JSON through manifests, Fbank and the loader to one loss."""
        def segment(name, channel, start, end, turn):
            return dict(id=name, channelIndex=channel, start=start, end=end, text="好",
                        attributes=dict(speaker=f"S{channel}", turn=turn))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            with wave.open(str(root / "raw/a_seg1.wav"), "wb") as f:
                f.setparams((2, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(torch.randint(-9000, 9000, (48000, 2), dtype=torch.int16).numpy().tobytes())
            (root / "raw/a_seg1.json").write_text(json.dumps(dict(instances=[
                segment("a", 0, 0.0, 1.0, "complete"),
                segment("b", 1, 1.2, 1.6, "backchannel"),
                segment("c", 1, 2.0, 2.8, "incomplete"),
            ])), encoding="utf-8")
            cuts_dir = root / "cuts"
            prepare_dataset(root / "raw", cuts_dir, text_mode="raw", dev_ratio=0, test_ratio=0)
            subprocess.run([sys.executable, "-m", "dataprocessing.compute_fbank", "--manifest-dir",
                            str(cuts_dir), "--splits", "train"], check=True, capture_output=True)
            parser = argparse.ArgumentParser()
            DualAsrFbankDataModule.add_arguments(parser)
            args = parser.parse_args(["--smoothconv-fbank-dir", str(cuts_dir / "fbank"),
                                      "--num-workers", "0"])
            timing = train.encoder_frame_timing(self.params)
            corpus = DualAsrFbankDataModule(args, timing)
            batch = next(iter(corpus.valid_dataloaders(corpus.train_cuts())))
        self.assertEqual(batch["lane_text"], ["好<complete>", "", "", "好<backchannel>",
                                              "", "好<incomplete>"])
        self.assertEqual(batch["asr_valid"].tolist(), [[True, False], [False, True], [False, True]])
        # The holder after each segment end: own turn, the partner's floor, own turn.
        floors = [row[row != -100].tolist() for row in batch["floor_labels"]]
        self.assertEqual(floors, [[0], [1], [0]])
        for row, (channel, seconds) in zip(batch["floor_labels"], [(0, 1.0), (1, 0.4), (1, 0.8)]):
            last = int((seconds - timing[0]) / timing[1] + 1e-6)
            self.assertNotEqual(row[channel, last].item(), -100)
        loss, info = train.compute_loss(self.params, train.get_model(self.params), self.sp,
                                        batch, is_training=True)
        self.assertTrue(loss.isfinite())
        self.assertEqual(info["asr_count"], 3)

    def test_floor(self):
        tracker = PrefixEvents(self.sp)
        probs = [[.6, .4], [.1, .9]]
        feedback, complete = self.params.turn_ids[:2]
        tracker.observe_turns(120, [None, feedback], probs, 160, 0)
        self.assertIsNone(tracker.commit(160)[0]["floor_holder"])
        token = self.sp.piece_to_id("好")
        tracker.observe_turns(200, [token, token], probs, 240, 1)
        tracker.observe_turns(240, [complete, None], probs, 240, 2)
        self.assertEqual(tracker.commit(240)[0]["asr_delta"], "好")
        tracker.observe_turns(280, [None, feedback], probs, 320, 3)
        event, = tracker.commit(320)
        self.assertEqual(event["floor_probs"], {"A": .9, "B": .1})
        self.assertEqual(event["floor_holder"], "A")
        self.assertEqual(event["segment_text"], "好")
        self.assertEqual(event["asr_delta"], "")
        self.assertFalse(tracker.commit(320))
