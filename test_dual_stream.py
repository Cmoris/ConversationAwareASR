import unittest
from pathlib import Path

import numpy as np
import torch
from lhotse import Fbank, FbankConfig

from data.dual_channel_datamodule import boundary_targets
from data.tokenizer import Tokenizer
from dataprocessing.annotate_vad_vap import IGNORE
from dual_channel_asr_train import get_model
from model.dual_stream import StreamingFbank, StrictStreamingSession
from model.turn_events import TurnEvents
from test_dual_decode import small_model


class TestDualStream(unittest.TestCase):
    def test_boundary_targets(self):
        unknown = np.zeros(101, dtype=int)
        unknown[53:] = 1
        result = boundary_targets([
            (0, .12, True), (.13, .19, True), (.16, .2, True),
            (.22, .35, False), (.65, .99, True),
        ], unknown, 0, 16000, 16000, 1880, 640, 20)
        self.assertEqual(result[1], 1)
        self.assertEqual(result[3], IGNORE)
        self.assertEqual(result[7], IGNORE)
        self.assertEqual(result[11], IGNORE)
        self.assertEqual(result[-1], 0)
        self.assertEqual(sum(value == 1 for value in result), 1)

    @staticmethod
    def tokenizer():
        return Tokenizer.load(Path("dataprocessing/bpe"), "bpe")

    def test_event_order_and_floor(self):
        tokenizer = self.tokenizer()
        recognizer = TurnEvents(tokenizer, match_ms=80)
        events = []
        pieces = {
            40: (None, "嗯"), 120: (None, "<backchannel>"),
            200: ("好", None), 280: ("<complete>", None),
            360: (None, "嗯"), 440: (None, "<backchannel>"),
            520: ("好", "好"), 600: ("<complete>", "<incomplete>"),
            760: ("好", None),
        }
        peaks = {80: (0, .9), 240: (.9, 0), 400: (0, .9), 560: (.9, .9)}
        for time in range(0, 841, 40):
            ids = [tokenizer.piece_to_id(tag) if tag else None
                   for tag in pieces.get(time, (None, None))]
            recognizer.observe(time, peaks.get(time, (0, 0)), ids, available_ms=(time+79)//80*80)
            if time % 80 == 0:
                events.extend(recognizer.commit(time))
        events.extend(recognizer.commit(850, final=True))
        self.assertEqual([e["end_ms"] for e in events], [80, 240, 400, 560, 560, 850])
        self.assertEqual([e["floor_holder"] for e in events], [None, "A", "A", None, None, None])
        self.assertEqual([e["emit_asr"] for e in events], [False, True, False, True, True, False])
        self.assertTrue(all(e["floor_conflict"] for e in events[3:5]))
        self.assertEqual(events[1]["tag_frame_ms"], 280)
        self.assertEqual(events[1]["tag_emitted_ms"], 320)
        self.assertEqual(events[-1]["boundary_source"], "eof")
        self.assertEqual(len({e["event_id"] for e in events}), 6)
        self.assertEqual(recognizer.commit(850, final=True), [])

    def test_unpaired_boundary_and_late_tag(self):
        tokenizer = self.tokenizer()
        recognizer = TurnEvents(tokenizer, match_ms=80)
        recognizer.observe(0, (0, 0), (tokenizer.piece_to_id("好"), None))
        recognizer.observe(40, (.9, 0), (None, None))
        recognizer.observe(80, (0, 0), (None, None))
        recognizer.observe(200, (0, 0), (None, None))
        first, = recognizer.commit(240)
        self.assertEqual(first["boundary_source"], "boundary")
        recognizer.observe(280, (0, 0), (tokenizer.piece_to_id("<complete>"), None))
        late, = recognizer.commit(320, final=True)
        self.assertTrue(late["late"])
        self.assertEqual(late["end_ms"], 40)
        self.assertEqual(late["asr_delta"], "")
        self.assertIsNone(late["floor_holder"])

    @torch.inference_mode()
    def test_strict_audio_partition_and_causality(self):
        torch.manual_seed(3)
        _, params = small_model("zapformer")
        params.update(chunk_size="2", left_context_frames="16", strict_streaming=True,
                      use_ctc=True, use_transducer=False, interaction_left_context=5,
                      long_context_blocks=2)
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
            self.assertTrue(all(state.size(1) <= 5 for state in local))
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
