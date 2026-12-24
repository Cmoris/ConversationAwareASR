import unittest
from itertools import product

import torch

import dual_channel_asr_train as train
from model.encoders.zipformer import Zipformer2
from model.encoders.zapformer.zapformer import Zapformer
from model.position_embedding import AbsolutePositionalEmbedding, RotaryPositionalEmbedding


class TestDualEncoders(unittest.TestCase):
    def test_defaults(self):
        for name, dims in [("zipformer", "192,256,384,512,384,256"),
                           ("zapformer", "320,512,768,512")]:
            args = [] if name == "zipformer" else ["--encoder-type", name]
            params = train.AttributeDict(vars(train.get_parser().parse_args(args)))
            train.resolve_encoder_defaults(params)
            self.assertEqual(params.encoder_type, name)
            self.assertEqual(params.encoder_dim, dims)

    @torch.no_grad()
    def test_streaming_positions(self):
        torch.manual_seed(22)
        for cls, mode in product((Zipformer2, Zapformer), ("relative", "rope", "absolute")):
            with self.subTest(encoder=cls.__name__, mode=mode):
                extra = (dict(input_dim=64, conv_params=7) if cls is Zapformer
                         else dict(encoder_unmasked_dim=32, cnn_module_kernel=7))
                encoder = cls(
                    encoder_dim=64, num_encoder_layers=1, num_heads=4,
                    query_head_dim=16, downsampling_factor=(1, 2), causal=True,
                    chunk_size=(16,), left_context_frames=(32,),
                    positional_embedding=mode, **extra,
                ).eval()
                states = (encoder.get_init_caches(2) if cls is Zapformer
                          else encoder.get_init_states(2))
                x = torch.randn(48, 2, 64)
                full, _ = encoder(x, torch.tensor([48, 48]), torch.zeros(2, 48, dtype=torch.bool))
                chunks = []
                for offset in (0, 16, 32):
                    mask = torch.arange(48).expand(2, -1) < 32 - offset
                    chunk, _, states = encoder.streaming_forward(
                        x[offset:offset + 16], torch.tensor([16, 16]), states, mask,
                        position_offset=offset,
                    )
                    chunks.append(chunk)
                torch.testing.assert_close(torch.cat(chunks), full, atol=1e-5, rtol=1e-5)

    def test_joint_step(self):
        torch.manual_seed(12)
        configs = [
            ("zipformer", 64, ["--encoder-unmasked-dim", "32", "--cnn-module-kernel", "7",
                               "--feedforward-dim", "128"]),
            ("zapformer", 96, ["--base-dim", "8", "--conv-params", "7",
                               "--feedforward-multiple", "2"]),
        ]
        modes = ("relative", "rope", "absolute")
        for (name, width, extra), raw, mode in product(configs, (False, True), modes):
            with self.subTest(encoder=name, raw=raw, position=mode):
                params = train.AttributeDict(vars(train.get_parser().parse_args([
                    "--positional-embedding", mode, "--partial-rotary-factor", "0.5",
                    "--encoder-type", name, "--use-ctc", "true", "--encoder-dim", "64",
                    "--downsampling-factor", "1,2", "--num-encoder-layers", "1",
                    "--num-heads", "4", "--query-head-dim", "16", "--value-head-dim", "16",
                    "--decoder-dim", "64", "--joiner-dim", "64", *extra,
                ])))
                params.update(feature_dim=80, subsampling_factor=4, blank_id=0, vocab_size=16, turn_ids=[7, 8, 9, 10], segment_id=11,
                              batch_idx_train=1, warm_step=100, simple_loss_scale=0.5,
                              ctc_loss_scale=0.2)
                # 400-sample receptive field and 320-sample stride, as in training.
                params.update(use_raw_wav=raw, feature_grad_mult=0.1,
                              feature_enc_layers=[(8, 10, 5)] + [(8, 3, 2)] * 4 + [(8, 2, 2)] * 2)
                model = train.get_model(params)
                calls = []
                def track_position(module, inputs, output):
                    calls.append(type(module))

                for module in model.encoder.modules():
                    if isinstance(module, (AbsolutePositionalEmbedding, RotaryPositionalEmbedding)):
                        module.register_forward_hook(track_position)
                    if isinstance(module, RotaryPositionalEmbedding):
                        self.assertEqual(module.rotary_dim, 8)
                optimizer = torch.optim.AdamW(train.get_parameter_groups_with_lrs(model, 3e-4))
                batch = {
                    "inputs": torch.randn(2, 2, 65, 80),
                    "input_lens": torch.tensor([65, 7]),
                    "asr_valid": torch.tensor([[True, False], [False, False]]),
                    "lane_text": ["abcd<complete>", "", "", ""],
                    "floor_labels": torch.full((2, 2, 15), -100),
                }
                batch["floor_labels"][0, :, :8] = 0
                batch["floor_labels"][0, 0, 2] = 1
                if raw:
                    batch["inputs"] = torch.randn(2, 2, 9360, requires_grad=True)
                    batch["input_lens"] = torch.tensor([9360, 70])
                    with self.assertRaises(ValueError):
                        model.encode_for_inference(batch["inputs"][:, 0], batch["input_lens"])
                loss, info = train.compute_loss(params, model, self, batch, is_training=True)
                expected = {"relative": [], "absolute": [AbsolutePositionalEmbedding],
                            "rope": [RotaryPositionalEmbedding] * 2}
                self.assertEqual(calls, expected[mode])
                self.assertTrue(loss.isfinite())
                self.assertEqual(info["asr_count"], 1)
                self.assertGreater(info["floor_loss"], 0)
                loss.backward()
                for module in (model.encoder, model.joiner, model.ctc_output, model.interaction,
                               model.floor_head):
                    grads = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(g.isfinite().all() for g in grads))
                    self.assertTrue(any(g.abs().sum() > 0 for g in grads))
                if raw:
                    self.assertEqual(info["frames"], 16)
                    self.assertTrue((batch["inputs"].grad[0].abs().sum(-1) > 0).all())
                    self.assertEqual(batch["inputs"].grad[1, :, 70:].count_nonzero(), 0)
                    self.assertIsNotNone(next(model.feature_extractor.parameters()).grad)
                optimizer.step()
                model.eval()
                with torch.no_grad():
                    out = model.encode_for_inference(batch["inputs"], batch["input_lens"])
                    # Swapping physical channels swaps every per-lane output.
                    swapped = model.encode_for_inference(batch["inputs"].flip(1), batch["input_lens"])
                    for key in ("encoder_out", "floor_logits", "vad_logits"):
                        torch.testing.assert_close(swapped[key], out[key].flip(1), atol=1e-4, rtol=1e-4)
                    if raw:
                        short = model.encode_for_inference(batch["inputs"][1:, :, :70], torch.tensor([70]))
                        self.assertEqual(short["lengths"].tolist(), [1])
                        self.assertTrue(short["floor_logits"].isfinite().all())
                    # Causal: a prefix gives the same outputs on its frames.
                    if not raw and params.causal:
                        prefix = model.encode_for_inference(batch["inputs"][:1, :, :41], torch.tensor([41]))
                        n = prefix["lengths"].item()
                        torch.testing.assert_close(prefix["floor_logits"][0, :, :n],
                                                   out["floor_logits"][0, :, :n],
                                                   atol=1e-4, rtol=1e-4)
                self.assertEqual(out["encoder_out"].shape, (2, 2, 15, width))
                self.assertEqual(out["lengths"].tolist(), [15, 1])
                self.assertEqual(out["floor_logits"].shape, (2, 2, 15, 2))
                self.assertEqual(out["vap_logits"].shape, (2, 15, 256))
                self.assertTrue(out["floor_logits"].isfinite().all())

    @torch.no_grad()
    def test_long_context_blocks(self):
        from model.dual_model import LongContextBranch

        torch.manual_seed(5)
        branch = LongContextBranch(16, num_heads=4, pool=5, history_blocks=2).eval()
        x = torch.randn(1, 2, 31, 16)
        full = branch(x)
        # Frames before the first complete block are untouched.
        torch.testing.assert_close(full[:, :, :4], x[:, :, :4])
        self.assertFalse(torch.allclose(full[:, :, 4], x[:, :, 4]))
        # Any prefix gives identical outputs: a block is only visible from
        # its last frame on, never backfilled to earlier frames.
        for n in range(1, 31):
            torch.testing.assert_close(branch(x[:, :, :n]), full[:, :, :n], atol=1e-6, rtol=1e-6)
        # Frame 29 sees blocks 4 and 5 only (history of 2 blocks).
        y = x.clone()
        y[:, :, :20] = torch.randn(1, 2, 20, 16)
        torch.testing.assert_close(branch(y)[:, :, 29], full[:, :, 29], atol=1e-6, rtol=1e-6)
        # Channel swap swaps the outputs.
        torch.testing.assert_close(branch(x.flip(1)), full.flip(1), atol=1e-6, rtol=1e-6)

    @staticmethod
    def encode(texts, out_type):
        return [[3, 4, 5, 6, 7] if t else [] for t in texts]


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
