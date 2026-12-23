"""CPU checks for checkpoint loading, dual ASR predictions and streaming."""
import json
import io
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

import torch

import dual_decode as offline
import dual_streaming_decode as streaming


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
    return offline.get_model(p).eval(), p


class TestDualDecode(unittest.TestCase):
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
            ]:
                model, params = small_model(name, raw, causal, strict=strict)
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
                with redirect_stdout(io.StringIO()):
                    offline.run(streaming.get_parser().parse_args(argv), streaming.decode_batch, "streaming")
                results = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
                self.assertTrue(results[-1]["final"])
                self.assertGreater(len(results), 1)
                self.assertFalse(any(r["final"] for r in results[:-1]))
                if raw or not causal or strict:
                    for got, want in zip(results[-1]["lanes"], final["lanes"]):
                        self.assertEqual(got["text"], want["text"])
                if strict:
                    self.assertTrue(all(row["stream_mode"] == "strict" for row in results))
                    self.assertTrue(all(row["lanes_are_deltas"] for row in results[:-1]))
                    self.assertEqual(results[-1]["input_samples"], 16100)

    def test_cer(self):
        self.assertEqual(offline.edit_distance(["a", "b", "c"], ["b", "z"]), 2)
        self.assertEqual(offline.edit_error_counts("abc", "bz"), (2, 0, 1, 1))
        self.assertEqual(offline.edit_error_counts("你好", "你 好"), (0, 0, 0, 0))
        self.assertEqual(offline.split_tags("好<complete>嗯<backchannel>啊<seg>"),
                         ("好嗯啊", ["complete", "backchannel", "seg"]))


if __name__ == "__main__":
    unittest.main()
