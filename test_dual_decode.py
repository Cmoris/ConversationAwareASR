"""CPU checks for checkpoint loading, dual ASR/turn predictions and streaming."""
import json
import tempfile
import unittest
from unittest.mock import patch
import wave
from pathlib import Path

import torch
import k2
import sentencepiece as spm
from dataprocessing.floor_sessions import SYMBOLS

import dual_decode as offline
import dual_streaming_decode as streaming


def small_model(name="zipformer", raw=False, causal=True, position="relative"):
    extra = (["--encoder-unmasked-dim", "32", "--cnn-module-kernel", "7",
              "--feedforward-dim", "128"] if name == "zipformer" else
             ["--base-dim", "8", "--conv-params", "7", "--feedforward-multiple", "2"])
    p = offline.AttributeDict(vars(offline.training_parser().parse_args([
        "--encoder-type", name, "--use-ctc", "true", "--encoder-dim", "64",
        "--downsampling-factor", "1,2", "--num-encoder-layers", "1",
        "--num-heads", "4", "--query-head-dim", "16", "--value-head-dim", "16",
        "--decoder-dim", "64", "--joiner-dim", "64", "--causal", str(causal),
        "--chunk-size", "2", "--use-transducer", "true", "--left-context-frames", "32",
        "--positional-embedding", position, *extra,
    ])))
    p.update(feature_dim=80, feature_grad_mult=0.1, blank_id=0, vocab_size=32, lang_type="bpe", lang=Path("dataprocessing/bpe"),
             turn_token_ids=dict(zip(SYMBOLS, range(3, 8))),
             use_raw_wav=raw, feature_enc_layers=[(8, 10, 5)] + [(8, 3, 2)] * 4 + [(8, 2, 2)] * 2)
    return offline.get_model(p).eval(), p


class TestDualDecode(unittest.TestCase):
    @torch.no_grad()
    def test_cache(self):
        for name in ("zipformer", "zapformer"):
            for mode in ("relative", "absolute", "rope"):
                model, p = small_model(name, position=mode)
                x = torch.randn(1, 2, 40, 80)
                chunks = list(streaming.cached_states(model, x, p))
                self.assertEqual([c[1] for c in chunks], [False] * 9 + [True])
                full = model.encode_for_inference(x, torch.tensor([40]))
                torch.testing.assert_close(chunks[-1][2], full["encoder_out"], atol=1e-5, rtol=1e-5)
                self.assertEqual(full["ctc_log_probs"].shape, (1, 2, 10, p.vocab_size))
                for n in (4, 12, 28):
                    partial = model.encode_dual(x[:, :, :n], torch.tensor([n]))
                    torch.testing.assert_close(chunks[n // 4 - 1][2], partial["encoder_out"],
                                               atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_completed_blocks_only(self):
        model, _ = small_model()
        branch = model.long_context
        x = torch.randn(2, 14, 64)
        fused, (history, pending, latest) = branch(x, None, return_cache=True)
        self.assertEqual(history.own.size(1), 2)
        self.assertEqual(pending.size(1), 4)
        torch.testing.assert_close(fused[:, :4], x[:, :4])

        # Independently compute both block updates and verify their exact
        # release frames, including the unfinished third block at EOF.
        pooled = torch.stack((x[:, :5].mean(1), x[:, 5:10].mean(1)), dim=1)
        updates, _ = branch.interaction(pooled, branch.history_steps)
        torch.testing.assert_close(latest, updates[:, 1:])
        for start, stop, k in [(4, 9, 0), (9, 14, 1)]:
            local = x[:, start:stop]
            context = updates[:, k:k+1].expand_as(local)
            gate = branch.gate(torch.cat((local, context), -1)).sigmoid()
            torch.testing.assert_close(fused[:, start:stop], local + gate * context)

        # Changing a block's last input must not change any earlier output.
        states = x.unsqueeze(0)
        lengths = torch.tensor([14])
        original, _ = model.interact(states, lengths)
        for cut in (4, 9, 12):
            changed = states.clone()
            changed[:, :, cut:] = torch.randn_like(changed[:, :, cut:])
            result, _ = model.interact(changed, lengths)
            torch.testing.assert_close(original["encoder_out"][:, :, :cut],
                                       result["encoder_out"][:, :, :cut])
            for key in ("boundary_logits", "vad_logits", "vap_logits"):
                torch.testing.assert_close(original[key][:, :cut], result[key][:, :cut])

    @torch.no_grad()
    def test_multiscale_streaming(self):
        model, _ = small_model()
        # More than 30 s, with packet boundaries splitting pools and attention tiles.
        x = torch.randn(1, 2, 767, 64)
        lengths = torch.tensor([x.size(2)])
        full, _ = model.interact(x, lengths, return_cache=False)
        chunks, cache = [], None
        start = 0
        for end in (1, 4, 5, 8, 12, 127, 263, 741, 754, 755, 767):
            out, cache = model.interact(x[:, :, start:end], torch.tensor([end-start]), cache)
            self.assertEqual(cache.pending.size(1), end % 5)
            self.assertEqual(cache.latest.shape, (2, 1, 64))
            for layer in cache.local:
                self.assertEqual(layer.own.size(1), min(end, 100))
                self.assertEqual(layer.cross.shape, layer.own.shape)
            if end < 5:
                self.assertIsNone(cache.long)
            else:
                self.assertEqual(cache.long.own.size(1), min(end // 5, 150))
                self.assertEqual(cache.long.cross.shape, cache.long.own.shape)
            chunks.append(out)
            start = end
        for key in ("encoder_out", "boundary_logits", "vad_logits", "vap_logits"):
            actual = torch.cat([c[key] for c in chunks], 2 if key == "encoder_out" else 1)
            torch.testing.assert_close(actual, full[key], atol=1e-5, rtol=1e-5)
        swapped, _ = model.interact(x.flip(1), lengths, return_cache=False)
        torch.testing.assert_close(swapped["encoder_out"], full["encoder_out"].flip(1))
        torch.testing.assert_close(swapped["vap_logits"],
                                   full["vap_logits"].unflatten(-1, (16, 16)).transpose(-1, -2).flatten(-2))

    def test_dual_targets(self):
        for raw in (False, True):
            model, _ = small_model(raw=raw)
            x = torch.randn(1, 2, 6400) if raw else torch.randn(1, 2, 40, 80)
            lengths = torch.tensor([x.size(2)])
            with self.assertRaisesRegex(ValueError, "two ASR"):
                model(x, lengths, k2.RaggedTensor([[1, 3]]))
            labels = torch.zeros(1, 10, 2)
            losses, outputs = model(
                x, lengths, k2.RaggedTensor([[8, 3], [9, 4]]),
                boundary_labels=labels, vad_labels=labels, vap_labels=labels[..., 0],
                return_aux_outputs=True,
            )
            self.assertEqual(outputs["asr_count"], 2)
            self.assertEqual(outputs["boundary_logits"].shape, (1, 10, 2))
            self.assertEqual(outputs["vap_logits"].shape, (1, 10, 256))
            sum(loss.sum() for loss in losses).backward()
            self.assertIsNotNone(model.frame_head.weight.grad)
            for layer in [*model.interaction, model.long_context.interaction]:
                for attention in (layer.self_attn, layer.cross_attn):
                    grad = attention.in_proj_weight.grad
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            self.assertGreater(model.long_context.gate.weight.grad.abs().sum().item(), 0)

    def test_cached_ctc_repeats(self):
        # The repeated Turn token in A must collapse across chunks until
        # a blank appears. The two lanes have independent blank histories.
        model, params = small_model()
        model.ctc_output = torch.nn.Identity()
        paths = torch.tensor([[3, 3, 0, 3, 8], [0, 4, 4, 0, 4]])
        chunks = [(4 * (i + 1), i == 4, torch.nn.functional.one_hot(
            paths[:, i:i+1], num_classes=32).unsqueeze(0)) for i in range(5)]

        class Tokenizer:
            def decode(self, rows):
                return [str(row) for row in rows]

        with patch.object(streaming, "cached_chunks", return_value=chunks):
            results = list(streaming.cached_ctc(model, Tokenizer(), params, None, False))
        self.assertEqual(results[1]["tracks"]["A"]["turns"], ["backchannel"])
        self.assertEqual(results[-1]["tracks"]["A"]["marked_text"], "[3, 3, 8]")
        self.assertEqual(results[-1]["tracks"]["B"]["marked_text"], "[4, 4]")

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(["hello world", "test conversation"] * 20),
                model_prefix=str(root / "bpe"), vocab_size=32, model_type="bpe",
                user_defined_symbols=["<blk>", "<sos/eos>", *SYMBOLS],
                unk_id=2, bos_id=-1, eos_id=-1, minloglevel=2,
            )
            wav = root / "audio.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((2, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(torch.randint(-9000, 9000, (16100, 2), dtype=torch.int16).numpy().tobytes())
            for name, raw, causal, method in [
                ("zipformer", False, True, "ctc"),
                ("zipformer", False, True, "greedy_search"),
                ("zapformer", True, True, "ctc"),
                ("zipformer", False, False, "modified_beam_search"),
            ]:
                model, params = small_model(name, raw, causal)
                params.lang = root
                torch.save(dict(params, model=model.state_dict()), root / "epoch-1.pt")
                argv = ["--wav", str(wav), "--device", "cpu", "--exp-dir", tmp,
                        "--decoding-method", method,
                        "--output-dir", tmp]
                offline.run(offline.get_parser().parse_args(argv))
                output = root / "predictions.jsonl"
                final = json.loads(output.read_text(encoding="utf8"))
                self.assertEqual(set(final["tracks"]), {"A", "B"})
                for track in final["tracks"].values():
                    self.assertTrue(set(track["turns"]) <= {s[1:-1] for s in SYMBOLS})
                offline.run(streaming.get_parser().parse_args(argv), streaming.decode_batch, "streaming")
                results = [json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
                self.assertTrue(results[-1]["final"])
                self.assertGreater(len(results), 1)
                self.assertFalse(any(r["final"] for r in results[:-1]))
                self.assertEqual(results[-1]["tracks"], final["tracks"])

    def test_wer(self):
        self.assertEqual(offline.edit_distance(["a", "b", "c"], ["b", "z"]), 2)


if __name__ == "__main__":
    unittest.main()
