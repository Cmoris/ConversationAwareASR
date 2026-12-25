"""CPU checks for checkpoint loading, dual ASR predictions and streaming."""
import json
import io
import os
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path, PosixPath, WindowsPath

import torch

import dual_decode as offline
import dual_streaming_decode as streaming
from data.tokenizer import Tokenizer
from utils.checkpoint import read_checkpoint


class ForeignCheckpointPath:
    def __reduce__(self):
        return (PosixPath if os.name == "nt" else WindowsPath), ("dataprocessing", "bpe")


def small_model(name="zipformer", raw=False, causal=True, position="relative", strict=False):
    extra = (["--encoder-unmasked-dim", "32", "--cnn-module-kernel", "7",
              "--feedforward-dim", "128"] if name == "zipformer" else
             ["--base-dim", "8", "--conv-params", "7", "--feedforward-multiple", "2"])
    p = offline.AttributeDict(vars(offline.training_parser().parse_args([
        "--encoder-type", name, "--use-ctc", "true", "--encoder-dim", "64",
        "--downsampling-factor", "1,2", "--num-encoder-layers", "1",
        "--num-heads", "4", "--query-head-dim", "16", "--value-head-dim", "16",
        "--decoder-dim", "64", "--joiner-dim", "64", "--causal", str(causal),
        "--chunk-size", "16", "--left-context-frames", "32",
        "--positional-embedding", position, *extra,
        *(["--strict-streaming", "true", "--chunk-size", "2"] if strict else []),
    ])))
    p.update(feature_dim=80, feature_grad_mult=0.1, blank_id=0, vocab_size=5000, lang_type="bpe", lang=Path("dataprocessing/bpe"),
             use_raw_wav=raw, feature_enc_layers=[(8, 10, 5)] + [(8, 3, 2)] * 4 + [(8, 2, 2)] * 2)
    from dual_channel_asr_train import configure_turn_vocab
    configure_turn_vocab(p, Tokenizer.load(p.lang, p.lang_type))
    return offline.get_model(p).eval(), p


class TestDualDecode(unittest.TestCase):
    def test_foreign_checkpoint_paths(self):
        checkpoint = io.BytesIO()
        torch.save(dict(lang=ForeignCheckpointPath(), model={"weight": torch.ones(1)}), checkpoint)
        checkpoint.seek(0)
        loaded = read_checkpoint(checkpoint)
        self.assertEqual(offline.configured_path(loaded["lang"]), Path("dataprocessing/bpe"))
        torch.testing.assert_close(loaded["model"]["weight"], torch.ones(1))

    @torch.no_grad()
    def test_cache(self):
        for name in ("zipformer", "zapformer"):
            for mode in ("relative", "absolute", "rope"):
                model, p = small_model(name, position=mode)
                x = torch.randn(1, 2, 103, 80)
                chunks = list(streaming.cached_states(model, x, p))
                self.assertEqual([c[1] for c in chunks], [False, False, True])
                encoded = chunks[-1][2]
                original, lens = model._prepare_encoder_input(x, torch.tensor([103]))
                full, _ = model.forward_encoder(original, lens)
                torch.testing.assert_close(encoded, full.unflatten(0, (1, 2)), atol=1e-5, rtol=1e-5)
                # Include odd and partial final chunks, and an unused last frame (72).
                for n in (4, 40, 41, 42, 72, 73, 77, 100, 101):
                    parts = list(streaming.cached_states(model, x[:, :, :n], p))
                    original, lens = model._prepare_encoder_input(x[:, :, :n], torch.tensor([n]))
                    full, _ = model.forward_encoder(original, lens)
                    torch.testing.assert_close(parts[-1][2], full.unflatten(0, (1, 2)),
                                               atol=1e-5, rtol=1e-5)
                    self.assertEqual(parts[-1][0], n)
                    self.assertEqual(sum(c[1] for c in parts), 1)
                    self.assertEqual(parts[-1][2].size(2), ((max(9, n) - 7) // 2 + 1) // 2)
                    self.assertTrue(parts[-1][2].isfinite().all())

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "audio.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((2, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(torch.randint(-9000, 9000, (16100, 2), dtype=torch.int16).numpy().tobytes())
            for name, raw, causal, method, strict in [
                ("zipformer", False, True, "greedy_search", False),
                ("zapformer", True, True, "ctc", False),
                ("zipformer", False, False, "modified_beam_search", False),
                ("zapformer", False, True, "ctc", True),
                ("zapformer", False, True, "greedy_search", True),
                ("zipformer", False, True, "greedy_search", True),
            ]:
                model, params = small_model(name, raw, causal, strict=strict)
                if strict and method == "greedy_search":
                    tokenizer = Tokenizer.load(params.lang, params.lang_type)
                    with torch.no_grad():
                        model.joiner.output_linear.weight.zero_()
                        model.joiner.output_linear.bias.zero_()
                        model.joiner.output_linear.bias[tokenizer.piece_to_id("好")] = 10
                torch.save(dict(params, model=model.state_dict()), root / "epoch-1.pt")
                argv = ["--wav", str(wav), "--device", "cpu", "--exp-dir", tmp,
                        "--decoding-method", method,
                        "--output-dir", tmp]
                with redirect_stdout(io.StringIO()):
                    offline.run(offline.get_parser().parse_args(argv))
                output = root / "predictions.jsonl"
                final = json.loads(output.read_text(encoding="utf8"))
                self.assertEqual(len(final["lanes"]), 2)
                self.assertEqual(set(final["lanes"][0]), {"text", "plain_text", "turns"})
                with redirect_stdout(io.StringIO()) as stdout:
                    offline.run(streaming.get_parser().parse_args(argv), streaming.decode_batch, "streaming")
                results = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
                self.assertTrue(results[-1]["final"])
                self.assertGreater(len(results), 1)
                self.assertFalse(any(r["final"] for r in results[:-1]))
                self.assertTrue(all(lane["reference"] is None
                                    for row in results for lane in row["lanes"]))
                if raw or not causal or strict:
                    for got, want in zip(results[-1]["lanes"], final["lanes"]):
                        self.assertEqual(got["text"], want["text"])
                if strict:
                    self.assertTrue(all(row["stream_mode"] == "strict" for row in results))
                    self.assertTrue(all(row["lanes_are_deltas"] for row in results[:-1]))
                    self.assertEqual(results[-1]["input_samples"], 16100)
                    if method == "greedy_search":
                        self.assertIn("好", results[-1]["lanes"][0]["text"])
                        self.assertEqual(json.loads(stdout.getvalue().splitlines()[-1]), results[-1])

    def test_dataset_sampling_and_batch_contract(self):
        from unittest.mock import patch

        from lhotse import CutSet
        from lhotse.testing.dummies import dummy_cut

        from data import dual_channel_datamodule as windows
        from data_main import dual_channel_datamodule as segments

        _, params = small_model(strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fbank").mkdir()
            (root / "vad_test.jsonl.gz").touch()
            params.smoothconv_fbank_dir = root / "fbank"
            params.pop("sample_unit", None)
            left = dummy_cut(1)
            right = dummy_cut(2)
            right.id, right.channel = left.id, 1
            pair = (CutSet.from_cuts([left]), CutSet.from_cuts([right]))
            left.custom = dict(lane_text=["a", "b"], asr_valid=[True, True])
            features = torch.randn(1, 100, 80), torch.tensor([100])
            with (
                patch.object(windows, "collate_features", return_value=features) as window_features,
                patch.object(segments, "collate_features", return_value=features) as segment_features,
                patch.object(windows, "load_smoothconv_windows", return_value=pair) as window,
                patch.object(segments, "load_smoothconv_segments", return_value=pair) as segment,
            ):
                args = streaming.get_parser().parse_args([])
                original = next(streaming.batches(args, params))
                self.assertTrue(window.call_args.kwargs["whole_recordings"])
                self.assertTrue(original["asr_valid"].all())

                params.sample_unit = "segment"
                left.custom = dict(lane_text=["", "b"], asr_valid=[False, True],
                                   target_channel=1, turn_label_id=-100)
                for entry in (offline, streaming):
                    args = entry.get_parser().parse_args([])
                    batch = next(entry.batches(args, params))
                    self.assertEqual(batch.keys(), original.keys())
                    self.assertEqual(batch["lane_text"], ["", "b"])
                    self.assertEqual(batch["asr_valid"].tolist(), [[False, True]])
                    torch.testing.assert_close(batch["inputs"], original["inputs"])
                self.assertEqual(window_features.call_count, 2)
                self.assertEqual(segment_features.call_count, 4)
                self.assertEqual(segment.call_count, 2)
                window.assert_called_once()

    def test_streaming_dataset_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, params = small_model("zapformer", strict=True)
            checkpoint = root / "epoch-1.pt"
            torch.save(dict(params, model=model.state_dict()), checkpoint)
            batch = dict(ids=["test"], inputs=torch.randn(1, 2, 80, 80),
                         input_lens=torch.tensor([80]), lane_text=["好<complete>", "嗯"],
                         asr_valid=torch.tensor([[True, False]]))
            args = streaming.get_parser().parse_args(
                ["--checkpoint", str(checkpoint), "--device", "cpu", "--output-dir", tmp])
            batch.update(vad_labels=torch.ones(1, 2, 20), vap_labels=torch.zeros(1, 20, dtype=torch.long),
                         floor_labels=torch.full((1, 2, 20), -100))
            batch["floor_labels"][0, 0, 5] = 1
            args.batch_source = lambda *_: [batch]
            metrics = offline.run(args, streaming.decode_batch, "streaming")
            rows = [json.loads(line) for line in
                    (root / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
            self.assertGreater(len(rows), 1)
            self.assertTrue(rows[-1]["final"])
            for row in rows:
                self.assertEqual([lane["reference"] for lane in row["lanes"]], ["好<complete>", None])
            self.assertEqual(metrics["lanes_scored"], 1)
            self.assertEqual(metrics["reference_chars"], 1)
            self.assertEqual(metrics["reference_tags"], 1)
            self.assertEqual(metrics["vad"]["positive"], 36)
            self.assertEqual(metrics["vap"]["frames"], 18)
            self.assertEqual(metrics["floor"]["events"], 1)
            args.final_only = True
            final = offline.run(args, streaming.decode_batch, "streaming")
            full = offline.run(args)
            for key in ("vad", "vap", "floor", "turn"):
                self.assertEqual(metrics[key], final[key])
                self.assertEqual(metrics[key], full[key])

    def test_cer(self):
        self.assertEqual(offline.edit_distance(["a", "b", "c"], ["b", "z"]), 2)
        self.assertEqual(offline.edit_error_counts("abc", "bz"), (2, 0, 1, 1))
        self.assertEqual(offline.edit_error_counts("你好", "你 好"), (0, 0, 0, 0))
        self.assertEqual(offline.split_tags("好<complete>嗯<backchannel>啊<seg>"),
                         ("好嗯啊", ["complete", "backchannel", "seg"]))


if __name__ == "__main__":
    unittest.main()
