"""Tests for the v2 continuous session path."""

import gzip
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import wave

from dataprocessing.floor_sessions import activity_targets, normalize_turn
from dataprocessing.preparedata import prepare_dataset


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "data"
        self.root.mkdir()
        self.output = self.root.parent / "out"

    def pair(self, name, obj, channels=2):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".json").write_text(json.dumps(obj), encoding="utf-8")
        with wave.open(str(path.with_suffix(".wav")), "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(bytes(32000 * channels * 3))

    def run_session(self, delay=0):
        summary = prepare_dataset(self.root, self.output, cut_mode="session", delay_ms=delay)
        with gzip.open(self.output / "sessions_train.jsonl.gz", "rt", encoding="utf-8") as f:
            session, = map(json.loads, f)
        return summary, session

    def test_smooth(self):
        def segment(c, start, end, text, turn):
            return dict(channelIndex=c, start=start, end=end, text=text,
                        attributes=dict(speaker="AB"[c], turn=turn, other_turn=["wait"]))

        self.pair("source_seg1", dict(instances=[
            segment(0, 2.2, 3, "尾", "wait"),
            segment(0, 0, 2, "长<pause>句", "incomplete"),
            segment(1, .2, .4, "嗯", "backchannel"),
            segment(1, 2, 2.2, "啊", []),
            segment(1, 2.4, 3, "对", "complete"),
        ]))
        self.pair("SmoothConv-Bench/sample", {})
        self.pair("mono", {}, 1)
        summary, session = self.run_session(160)
        self.assertEqual(set(summary["splits"]), {"source", "mono"})
        self.assertEqual(summary["excluded"]["not_stereo"], ["mono.json"])
        self.assertEqual(session["asr_targets"],
                         ["长句<incomplete>尾<wait>", "嗯<backchannel>啊<seg>对<complete>"])
        self.assertEqual(session["events"][0]["kind"], "feedback")
        self.assertEqual([e["floor_holder"] for e in session["events"]], [None, "A", "A", None, None])
        self.assertTrue(session["events"][-1]["conflict"])
        self.assertEqual(session["events"][-1]["main_text"], "对")
        self.assertEqual(session["boundary"][53], [1, 0])
        self.assertEqual(session["turn_ids"][53], [2, -100])
        self.assertEqual(session["boundary"][58][1], 1)
        self.assertEqual(session["turn_ids"][58][1], -100)
        self.assertEqual(session["out_of_range"], 2)
        self.assertEqual(session["boundary"][-1], [0, 0])
        self.assertEqual(session["vad"], [[-100, -100]] * 75)
        self.assertEqual(session["vap"], [-100] * 75)

    def test_duplex(self):
        self.pair("sample", dict(wavInfo=dict(nTrack=2, fs=16000, timeLenInSec=3,
            vadFrmLenInMs=10, vadFlagPerFrmPerTrack=[[1, 0]] * 300,
            asr=[[dict(startInMs=0, endInMs=20, txt="a", state="<|complete|>"),
                  dict(startInMs=20, endInMs=40, txt="b", state="unknown")],
                 [dict(startInMs=0, endInMs=2000, labels=dict(txt="c"), state="wait")]])))
        _, session = self.run_session()
        self.assertEqual(session["collisions"], [[0, 0]])
        self.assertEqual(session["boundary"][0][0], -100)
        self.assertEqual(session["turn_ids"][0][0], -100)
        self.assertEqual(session["asr_targets"], ["a<complete>b<seg>", "c<wait>"])
        self.assertEqual(session["boundary"][49], [0, 1])
        self.assertEqual(session["vap"], [240] * 25 + [-100] * 50)
        self.assertIsNone(normalize_turn("<|not_complete|>"))

    def test_duplex_official_layout(self):
        from lhotse import Recording
        from lhotse.shar.lazy_pointer import close_all

        self.addCleanup(close_all)
        info = dict(wavInfo=dict(
            nTrack=2, fs=16000, timeLenInSec=3,
            asr=[[dict(startInMs=0, endInMs=400, txt="hello", state="<|complete|>")], []],
        ))
        for domain in ("Edu", "none_Edu"):
            self.pair(f"{domain}/sample", info)
            root = self.root / domain
            (root / "audios").mkdir()
            (root / "jsons").mkdir()
            (root / "sample.json").rename(root / "jsons/sample.json")
        edu = self.root / "Edu"
        with tarfile.open(edu / "audios/shard.tar", "w") as shard:
            shard.add(edu / "sample.wav", arcname="conversation/sample.wav")
        (edu / "sample.wav").unlink()
        chat = self.root / "none_Edu"
        (chat / "sample.wav").rename(chat / "audios/sample.wav")
        (chat / "jsons/missing.json").write_text(json.dumps(info), encoding="utf8")

        summary = prepare_dataset(self.root, self.output, cut_mode="session", duplex_layout=True)
        self.assertEqual(summary["excluded"]["missing_audio"], ["none_Edu/jsons/missing.json"])
        with gzip.open(self.output / "sessions_train.jsonl.gz", "rt", encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 2)
        for row, source in zip(rows, ("shar_ptr", "file")):
            rec = Recording.from_dict(row["recording"])
            self.assertEqual(rec.sources[0].type, source)
            self.assertEqual(rec.load_audio().shape, (2, 48000))
            self.assertEqual(row["asr_targets"], ["hello<complete>", ""])

    def test_activity_alignment(self):
        def targets(flags, width=40):
            return activity_targets(dict(vadFlagPerFrmPerTrack=flags, vadFrmLenInMs=width), 51)

        vad, vap = targets([[1, 0], [0, 1], [1, 1]], 30)
        self.assertEqual(vad[:3], [[.75, .25], [.5, 1], [-100, -100]])
        self.assertEqual(vap[0], -100)
        flags = [[0, 1]] + [[1, 0]] * 3 + [[0, 0]] * 2 + [[1, 1]] * 5 + [[0, 0]] * 40
        self.assertEqual(targets(flags)[1][0], 128)
        self.assertEqual(targets([row[::-1] for row in flags])[1][0], 8)
        flags[-1][1] = None
        self.assertEqual(targets(flags)[1][0], -100)
