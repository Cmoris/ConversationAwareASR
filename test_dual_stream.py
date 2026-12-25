import unittest
from pathlib import Path

import numpy as np
import torch
from lhotse import Fbank, FbankConfig

from data.tokenizer import Tokenizer
from dual_channel_asr_train import activity_frame_timing, get_model
from model.dual_stream import StreamingFbank, StrictStreamingSession
from test_dual_decode import small_model


class TestDualStream(unittest.TestCase):
    @staticmethod
    def tokenizer():
        return Tokenizer.load(Path("dataprocessing/bpe"), "bpe")

    @torch.inference_mode()
    def test_strict_audio_partition_and_causality(self):
        for encoder in ("zapformer", "zipformer"):
            with self.subTest(encoder=encoder):
                self.check_audio(encoder)

    def check_audio(self, encoder):
        torch.manual_seed(3)
        _, params = small_model(encoder)
        first = 0.1775 if encoder == "zipformer" else 0.1175
        self.assertEqual(activity_frame_timing(params), (first, 0.04))
        params.update(chunk_size="2", left_context_frames="16", strict_streaming=True,
                      use_ctc=True, use_transducer=False, interaction_left_context=5,
                      long_context_blocks=2)
        self.assertEqual(activity_frame_timing(params), (0.1175, 0.04))
        model = get_model(params).eval()
        tokenizer = self.tokenizer()
        audio = np.random.default_rng(4).normal(0, .1, (2, 19389)).astype(np.float32)

        full = np.stack([Fbank(FbankConfig()).extract(lane, 16000) for lane in audio])
        online = StreamingFbank()
        features = [online.push(audio[:, i:i+1733], final=i+1733 >= audio.shape[1])
                    for i in range(0, audio.shape[1], 1733)]
        np.testing.assert_allclose(np.concatenate(features, axis=1), full, atol=2e-6)

        def run(samples, size):
            outputs = []
            hook = model.ctc_output.register_forward_hook(lambda _, __, out: outputs.append(out))
            session = StrictStreamingSession(model, tokenizer, params)
            try:
                for i in range(0, samples.shape[1], size):
                    packet = samples[:, i:i+size]
                    last = i+size >= samples.shape[1]
                    session.push_audio(packet, final=last, start_sample=i)
                    if i == 0 or last:
                        retry = session.push_audio(packet, final=last, start_sample=i)
                        self.assertEqual(retry["token_deltas"], [[], []])
                        self.assertEqual(retry["events"], [])
            finally:
                hook.remove()
            self.assertLess(session.features.size(1), 9)
            local, (_, history) = session.recognition.dialogue_state
            self.assertTrue(all(t.size(1) <= 5 for pair in local for t in pair))
            self.assertLessEqual(history.size(2), 2)
            return torch.cat(outputs, dim=1)

        result = run(audio, 1280)
        torch.testing.assert_close(result, run(audio, 1733), atol=1e-5, rtol=1e-5)
        encoded = model.encode_for_inference(torch.from_numpy(full).unsqueeze(0),
                                             torch.tensor([full.shape[1]]))
        torch.testing.assert_close(result, model.ctc_output(encoded["encoder_out"][0]),
                                   atol=1e-5, rtol=1e-5)
        # The first frame's receptive field ends at sample 1,880 even if an
        # audio packet also contains later samples.
        modified = audio.copy()
        modified[:, 1880:] *= -1
        torch.testing.assert_close(result[:, :1], run(modified, 2560)[:, :1],
                                   atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
