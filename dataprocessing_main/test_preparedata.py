"""Regression tests using synthetic WAV/JSON pairs only."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest
import wave

from lhotse import CutSet, RecordingSet, SupervisionSet
import numpy as np

from dataprocessing_main.annotate_vad_vap import ActivityLabels, build_vad, duplex_native_vad
from dataprocessing_main.preparedata import (
    assign_floor, conversation_id, prepare_dataset, prepare_recording, split_conversations,
)


class ActivityLabelsTest(unittest.TestCase):
    def test_native_duplex_labels_and_shifted_decision(self):
        native = {"vadFrmLenInMs": 20, "vadFlagPerFrmPerTrack": [[1, 0], [0, 1], [-100, 0]]}
        self.assertEqual(duplex_native_vad(native, 65, 1000).tolist(),
                         [[1, 0]] * 2 + [[0, 1]] * 2 + [[-100, 0]] * 2 + [[-100, -100]])
        vad = np.zeros((300, 2), dtype=np.int8)
        vad[:16, 0] = 1
        labels = ActivityLabels(vad, 3000, 1000)
        self.assertEqual(labels.for_cut(0, 120)["vap_25hz"][0], 128)
        self.assertEqual(labels.for_cut(0, 120, first_decision_sample=120)["vap_25hz"], [0])

    def test_encoding_and_recording_tail(self):
        for a, b, code in [(0, 0, 0), (1, 0, 240), (0, 1, 15), (1, 1, 255)]:
            with self.subTest(a=a, b=b):
                vad = np.tile([a, b], (6000, 1))
                labels = ActivityLabels(vad, 60000, 1000).for_cut(0, 60000)
                self.assertEqual(labels["vap_25hz"], [code] * 1450 + [-100] * 50)
        vad = np.zeros((205, 2), dtype=np.int8)
        vad[4:14, 0] = 1  # exactly half of the first future bin
        vad[4:15, 1] = 1
        self.assertEqual(ActivityLabels(vad, 2050, 1000).for_cut(0, 40)["vap_25hz"], [8])

    def test_detection_refines_internal_gap_and_preserves_manual_feedback(self):
        instances = [
            {"start": 0, "end": 0.6, "channelIndex": 0, "text": "a<pause>b"},
            {"start": 0.2, "end": 0.25, "channelIndex": 1, "text": "m",
             "attributes": {"turn": "backchannel"}},
        ]
        detected = np.zeros((61, 2), dtype=bool)
        detected[:10, 0] = True
        detected[40:60, 0] = True
        vad = build_vad(instances, 605, 1000, detected=detected)
        self.assertEqual(vad[20:25].tolist(), [[0, 1]] * 5)
        self.assertEqual(vad[-1].tolist(), [-100, -100])
        self.assertEqual(build_vad([], 605, 1000)[0].tolist(), [-100, -100])


class AssignFloorTest(unittest.TestCase):
    @staticmethod
    def run_events(events):
        from types import SimpleNamespace
        sups = [SimpleNamespace(channel=c, end=e, custom={"turn": t}) for c, e, t in events]
        cuts = [SimpleNamespace(custom={"turn": t}) for _, _, t in events]
        assign_floor(sups, cuts)
        for sup, cut in zip(sups, cuts):
            self_check = {k: sup.custom[k] for k in ("floor_holder", "floor_event")}
            assert self_check == {k: cut.custom[k] for k in self_check}
        return [(s.custom["floor_holder"], s.custom["floor_event"]) for s in sups]

    def test_design_example(self):
        # Table 1.1 of the v2 design; input deliberately out of order.
        events = [(0, 4.5, "complete"), (0, 2.0, "incomplete"), (1, 2.4, "backchannel"),
                  (1, 6.2, "complete"), (0, 6.5, "backchannel"), (1, 8.5, "complete")]
        self.assertEqual(self.run_events(events), [
            (0, "main"), (0, "main"), (0, "feedback"), (1, "main"), (1, "feedback"), (1, "main")])

    def test_first_backchannel_unknown_and_ties(self):
        self.assertEqual(self.run_events([(1, 1.0, "backchannel"), (0, 2.0, None)]),
                         [(None, "feedback"), (None, "unresolved")])
        # Same end time: substantive beats backchannel; two substantive -> conflict.
        self.assertEqual(self.run_events([(0, 1.0, "backchannel"), (1, 1.0, "complete")]),
                         [(1, "feedback"), (1, "main")])
        self.assertEqual(self.run_events([(0, 0.5, "complete"), (0, 1.0, "complete"),
                                          (1, 1.0, "wait"), (1, 1.5, "backchannel")]),
                         [(0, "main"), (None, "main"), (None, "main"), (None, "feedback")])


class PrepareSmoothConvTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_pair(self, name="source_seg1_active", channels=2, duration=2):
        path = self.root / "input" / "edu_2ch" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path.with_suffix(".wav")), "wb") as stream:
            stream.setnchannels(channels)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(b"\0" * (48000 * channels * 2 * duration))
        segments = [
            {"id": "a", "channelIndex": 1, "start": 0.5, "end": 1.25,
             "text": "你好<pause>世界", "attributes": {
                 "speaker": "A1", "turn": "complete",
                 "speech event": ["stutter", "laugh"]}},
            {"id": "b", "channelIndex": 0, "start": 0.75, "end": 1.0,
             "text": "<unclear>", "attributes": {"speech event": ["throat clearing"]}},
        ]
        path.write_text(json.dumps({"instances": segments}, ensure_ascii=False), encoding="utf-8")
        return path

    def test_synchronized_channels_and_relative_supervision(self):
        path = self.make_pair(channels=4)
        recording, sups, cuts = prepare_recording(path, self.root / "input")
        self.assertEqual(recording.sampling_rate, 16000)
        self.assertEqual(cuts[0].channel, [0, 1, 2, 3])
        self.assertEqual(cuts[0].start, 0.5)
        self.assertEqual(sups[0].start, 0.5)
        self.assertEqual(cuts[0].supervisions[0].start, 0.0)
        self.assertEqual(len(cuts[0].supervisions), 1)  # overlapping annotation stays separate
        self.assertEqual(cuts[0].supervisions[0].channel, 1)
        self.assertEqual(cuts[0].supervisions[0].text, "你好世界")
        self.assertEqual(cuts[0].custom["speech_events"], ["stutter", "laugh"])
        self.assertEqual(cuts[0].custom["raw_text"], "你好<pause>世界")
        self.assertFalse(cuts[1].custom["asr_valid"])
        self.assertEqual(cuts[1].supervisions[0].text, "")
        with wave.open(str(path.with_suffix(".wav"))) as stream:
            self.assertEqual(stream.getframerate(), 48000)

    def test_target_mode_and_raw_text(self):
        path = self.make_pair()
        recording, _, cuts = prepare_recording(
            path, self.root / "input", cut_mode="target", sampling_rate=0, text_mode="raw")
        self.assertEqual(recording.sampling_rate, 48000)
        self.assertEqual(cuts[0].channel, 1)
        self.assertEqual(cuts[0].supervisions[0].text, "你好<pause>世界")

    def test_grouping_roundtrip_and_overwrite_guard(self):
        self.make_pair("source_seg1_active")
        self.make_pair("source_seg2_active")
        for i in range(9):
            self.make_pair(f"other{i}_seg1_active")
        # A class occurring only in dev still has the same column in all splits.
        assignments = split_conversations(["source"] + [f"other{i}" for i in range(9)])
        dev_group = next(g for g, split in assignments.items() if split == "dev")
        dev_path = self.root / "input" / "edu_2ch" / f"{dev_group}_seg1_active.json"
        dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
        dev_data["instances"][0]["attributes"]["speech event"] = ["whisper", "whisper"]
        dev_data["instances"][0]["attributes"]["turn"] = "wait"
        dev_data["instances"][0]["text"] = "你好\u200c世界😀"
        dev_path.write_text(json.dumps(dev_data), encoding="utf-8")
        output = self.root / "output"
        summary = prepare_dataset(self.root / "input", output)
        labels = json.loads((output / "speech_event_labels.json").read_text())
        turn_ids = json.loads((output / "turn_labels.json").read_text())
        self.assertEqual(turn_ids, {"backchannel": 0, "complete": 1, "incomplete": 2, "wait": 3})
        self.assertEqual(summary["num_turn_classes"], 4)
        self.assertEqual(summary["turn_class_names"], list(turn_ids))
        self.assertEqual(summary["turn_counts"]["wait"], 1)
        self.assertEqual(summary["num_speech_event_classes"], 4)
        self.assertEqual(summary["speech_event_class_names"], list(labels))
        self.assertEqual(summary["speech_event_counts"]["whisper"], 1)
        self.assertEqual([summary["splits"][s]["conversations"]
                          for s in ("train", "dev", "test")], [8, 1, 1])
        groups_by_split = {}
        for split in ("train", "dev", "test"):
            cuts = list(CutSet.from_file(output / f"smoothconv_cuts_{split}.jsonl.gz"))
            recordings = RecordingSet.from_file(output / f"recordings_{split}.jsonl.gz")
            sups = SupervisionSet.from_file(output / f"supervisions_{split}.jsonl.gz")
            self.assertEqual(len(sups), len(cuts))
            for supervision in sups:
                self.assertEqual(len(supervision.custom["speech_event_labels"]), 4)
                self.assertEqual(len(supervision.custom["turn_labels"]), 4)
                self.assertEqual(supervision.custom["turn_label_id"],
                                 turn_ids.get(supervision.custom["turn"], -100))
            for cut in cuts:
                self.assertIn(cut.recording_id, recordings)
                group = cut.custom["conversation_id"]
                self.assertEqual(groups_by_split.setdefault(group, split), split)
                self.assertEqual(cut.channel, [0, 1])
                self.assertEqual(cut.supervisions[0].start, 0)
                if group == dev_group and cut.custom["annotation_id"] == "a":
                    self.assertEqual(cut.supervisions[0].text, "你好\u200c世界😀")
                expected = [int(label in cut.custom["speech_events"]) for label in labels]
                self.assertEqual(cut.custom["speech_event_labels"], expected)
                self.assertEqual(cut.supervisions[0].custom["speech_event_labels"], expected)
                turn_id = turn_ids.get(cut.custom["turn"], -100)
                turn_vector = [int(i == turn_id) for i in range(len(turn_ids))]
                self.assertEqual(cut.custom["turn_label_id"], turn_id)
                self.assertEqual(cut.custom["turn_labels"], turn_vector)
                self.assertEqual(cut.supervisions[0].custom["turn_labels"], turn_vector)
                self.assertEqual(cut.custom["turn_label_present"], turn_id != -100)
                if split != "dev":
                    self.assertEqual(expected[labels["whisper"]], 0)
                    self.assertEqual(turn_vector[turn_ids["wait"]], 0)
        self.assertEqual(set(labels), {"laugh", "stutter", "throat clearing", "whisper"})
        with self.assertRaises(FileExistsError):
            prepare_dataset(self.root / "input", output)

    def test_missing_turn_is_not_inferred_from_other_turn(self):
        path = self.make_pair()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["instances"][0]["attributes"]["turn"] = None
        data["instances"][0]["attributes"]["other_turn"] = ["pause"]
        data["instances"][1]["attributes"]["turn"] = " "
        path.write_text(json.dumps(data), encoding="utf-8")
        output = self.root / "output"
        summary = prepare_dataset(self.root / "input", output, dev_ratio=0, test_ratio=0)
        self.assertEqual(summary["num_turn_classes"], 4)
        self.assertEqual(list(json.loads((output / "turn_labels.json").read_text())),
                         ["backchannel", "complete", "incomplete", "wait"])
        for cut in CutSet.from_file(output / "smoothconv_cuts_train.jsonl.gz"):
            self.assertFalse(cut.custom["turn_label_present"])
            self.assertEqual(cut.custom["turn_label_id"], -100)
            self.assertEqual(cut.custom["turn_labels"], [0, 0, 0, 0])
        data["instances"][0]["attributes"]["turn"] = ["complete"]
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "turn must be a string"):
            prepare_recording(path, self.root / "input")
        data["instances"][0]["attributes"]["turn"] = []
        path.write_text(json.dumps(data), encoding="utf-8")
        _, _, cuts = prepare_recording(path, self.root / "input")
        self.assertFalse(cuts[0].custom["turn_label_present"])
        self.assertIsNone(cuts[0].custom["turn"])
        self.assertEqual(cuts[0].custom["attributes"]["turn"], [])

    def test_missing_event_labels_are_distinguished_from_empty(self):
        path = self.make_pair()
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["instances"][0]["attributes"]["speech event"]
        data["instances"][1]["attributes"]["speech event"] = []
        path.write_text(json.dumps(data), encoding="utf-8")
        self.make_pair("another_seg1_active")
        output = self.root / "output"
        prepare_dataset(self.root / "input", output, dev_ratio=0, test_ratio=0)
        cuts = {c.custom["annotation_id"]: c for c in CutSet.from_file(
            output / "smoothconv_cuts_train.jsonl.gz") if c.custom["conversation_id"] == "source"}
        self.assertEqual(cuts["a"].custom["speech_event_labels"], [0, 0, 0])
        self.assertEqual(cuts["b"].custom["speech_event_labels"], [0, 0, 0])
        self.assertFalse(cuts["a"].custom["event_labels_present"])
        self.assertTrue(cuts["b"].custom["event_labels_present"])

    def test_invalid_channel_and_time_rejected(self):
        path = self.make_pair()
        data = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("channelIndex", 4), ("end", 10), ("start", -1)):
            modified = json.loads(json.dumps(data))
            modified["instances"][0][field] = value
            path.write_text(json.dumps(modified), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare_recording(path, self.root / "input")

    def test_redacted_intervals_are_excluded(self):
        path = self.make_pair()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["instances"].append({"start": 0.1, "end": 0.2, "channelIndex": 0,
                                  "sensitiveRedacted": True})
        path.write_text(json.dumps(data), encoding="utf-8")
        _, sups, cuts = prepare_recording(path, self.root / "input")
        self.assertEqual(len(sups), 2)
        self.assertEqual(len(cuts), 2)

    def test_cut_activity_uses_both_lanes_and_future_beyond_the_cut(self):
        path = self.make_pair(duration=4)
        data = json.loads(path.read_text(encoding="utf-8"))
        a, b = data["instances"]
        a.update(channelIndex=0, start=0.005, end=0.405, text="a")
        b.update(channelIndex=1, start=0.2, end=3.0, text="b")
        data["instances"].append({"start": 2.5, "end": 2.6, "channelIndex": 0,
                                  "sensitiveRedacted": True})
        path.write_text(json.dumps(data), encoding="utf-8")
        output = self.root / "output"
        prepare_dataset(self.root / "input", output, dev_ratio=0, test_ratio=0,
                        assume_annotated_gaps_silent=True)
        a_cut, b_cut = CutSet.from_file(output / "smoothconv_cuts_train.jsonl.gz")
        self.assertEqual(a_cut.custom["vad_25hz"][0], [1, 0])
        self.assertEqual(a_cut.custom["vad_25hz"][5], [1, 1])
        self.assertEqual(a_cut.custom["vap_25hz"][0], 135)
        self.assertEqual(a_cut.custom["vap_25hz"][-1], 15)
        self.assertEqual(b_cut.custom["vap_25hz"][7], -100)  # future includes redaction
        with gzip.open(output / "vad_train.jsonl.gz", "rt", encoding="utf-8") as stream:
            recording = json.loads(stream.readline())
        self.assertEqual(recording["recording_id"], a_cut.recording_id)
        self.assertEqual(recording["vad_100hz"][250], [-100, 1])

    def test_split_is_reproducible_and_ratios_validated(self):
        self.assertEqual(conversation_id("123_ABC_seg9_active"), "123_ABC")
        self.assertEqual(split_conversations(["a", "b", "c"]),
                         split_conversations(["c", "b", "a"]))
        self.assertEqual(set(split_conversations(["a", "b", "c"]).values()),
                         {"train", "dev", "test"})
        with self.assertRaises(ValueError):
            split_conversations(["a"], dev_ratio=0.7, test_ratio=0.4)

    def test_duplex_diarization_resolves_local_alias_and_supplies_activity(self):
        original = self.make_pair(duration=4)
        data_root = self.root / "duplex"
        annotation = data_root / "Edu/json/sample.json"
        audio = data_root / "Edu/audios/sample.wav"
        annotation.parent.mkdir(parents=True)
        audio.parent.mkdir(parents=True)
        original.with_suffix(".wav").replace(audio)
        lanes = [
            [{"startInMs": 0, "endInMs": 500, "labels": {"txt": "a"}}],
            [{"startInMs": 250, "endInMs": 750, "labels": {"txt": "b"},
              "speaker": {"segments": [{"speaker": "LOCAL_ALIAS"}]}}],
        ]
        annotation.write_text(json.dumps({
            "nTrack": 2, "asr": lanes, "speakerGlobal": {"byChannel": [
                {"channel": 0, "segments": [{"speaker": "A", "startInMs": 0, "endInMs": 500}]},
                {"channel": 1, "segments": [{"speaker": "B", "startInMs": 250, "endInMs": 750}]},
            ]},
        }), encoding="utf-8")
        output = self.root / "duplex_cuts"
        prepare_dataset(data_root, output, dataset_format="duplexconv", dev_ratio=0, test_ratio=0)
        a, b = CutSet.from_file(output / "smoothconv_cuts_train.jsonl.gz")
        self.assertEqual([cut.custom["attributes"]["speaker"] for cut in (a, b)], ["A", "B"])
        self.assertIn([1, 1], a.custom["vad_25hz"])
        self.assertTrue(all(value != -100 for value in a.custom["vap_25hz"]))


if __name__ == "__main__":
    unittest.main()
