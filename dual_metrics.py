"""Corpus metrics for paired offline and incremental ASR decoding."""

import re

import torch

from dataprocessing.annotate_vad_vap import IGNORE
from dataprocessing.preparedata import LANE_TAGS, TURN_CLASSES


TAG_PATTERN = re.compile("|".join(map(re.escape, LANE_TAGS)))


def split_tags(text):
    """Return (text without lane tags, tag names in order)."""
    return TAG_PATTERN.sub("", text), [t[1:-1] for t in TAG_PATTERN.findall(text)]


def cer_units(text):
    """Convert text into CER units; ignore whitespace for character counting."""
    if not isinstance(text, str):
        return list(text)
    return list(text.replace(" ", "").replace("\u3000", ""))


def alignment(reference, hypothesis):
    """Yield minimum-edit pairs in reverse order. Prefer substitutions on ties."""
    ref, hyp = cer_units(reference), cer_units(hypothesis)
    row = list(range(len(hyp) + 1))
    path = [bytearray([2]) * len(row)]
    for i, token in enumerate(ref, 1):
        prev, row = row, [i]
        directions = bytearray([1])
        for j, other in enumerate(hyp, 1):
            best = min(prev[j-1] + (token != other), prev[j] + 1, row[-1] + 1)
            directions.append(0 if best == prev[j-1] + (token != other)
                              else 1 if best == prev[j] + 1 else 2)
            row.append(best)
        path.append(directions)
    i, j = len(ref), len(hyp)
    while i or j:
        step = path[i][j]
        i -= step != 2
        j -= step != 1
        yield (ref[i] if step != 2 else None, hyp[j] if step != 1 else None)


def edit_error_counts(reference, hypothesis):
    insertions = deletions = substitutions = 0
    for ref, hyp in alignment(reference, hypothesis):
        if ref is None:
            insertions += 1
        elif hyp is None:
            deletions += 1
        elif ref != hyp:
            substitutions += 1
    return insertions + deletions + substitutions, insertions, deletions, substitutions


def edit_distance(reference, hypothesis):
    return edit_error_counts(reference, hypothesis)[0]


def percent(n, d):
    return 100.0 * n / d if d else None


def class_metrics(matrix, names):
    """Last column/row may represent deletions/insertions in Turn alignment."""
    scores = {}
    for i, name in enumerate(names):
        tp = int(matrix[i, i])
        ref, pred = int(matrix[i].sum()), int(matrix[:, i].sum())
        scores[name] = dict(reference=ref, predicted=pred, correct=tp,
                            precision_percent=percent(tp, pred), recall_percent=percent(tp, ref),
                            f1_percent=percent(2 * tp, ref + pred))
    valid = [v["f1_percent"] for v in scores.values() if v["f1_percent"] is not None]
    return dict(per_class=scores, macro_f1_percent=sum(valid) / len(valid) if valid else None)


def binary_counts(reference, predicted):
    valid = reference != IGNORE
    code = reference[valid].long() * 2 + predicted[valid].long()
    return torch.bincount(code, minlength=4).reshape(2, 2)


class DualMetrics:
    """Accumulate raw counts across recordings, ignoring invalid and padded targets."""

    def __init__(self):
        self.windows = self.decoded_lanes = self.nonempty_text_lanes = self.lanes_scored = 0
        self.reference_chars = self.ins = self.deletions = self.substitutions = 0
        self.tags = (*TURN_CLASSES, "gap")
        self.turn = torch.zeros(len(self.tags), len(self.tags), dtype=torch.long)
        self.floor = torch.zeros(2, 2, dtype=torch.long)

    def score_transcript(self, batch, index, result, streaming):
        final = result["final"]
        if final:
            self.windows += 1
        for channel, lane in enumerate(result["lanes"]):
            if final:
                self.decoded_lanes += 1
                self.nonempty_text_lanes += int(bool(lane["plain_text"].strip()))
            reference = None
            if "lane_text" in batch and batch["asr_valid"][index, channel]:
                reference = batch["lane_text"][2 * index + channel].replace("<seg>", "")
            if "lane_text" in batch or streaming:
                lane["reference"] = reference
            if not final or reference is None:
                continue
            self.lanes_scored += 1
            plain, turns = split_tags(reference)
            self.reference_chars += len(cer_units(plain))
            _, ins, dels, subs = edit_error_counts(plain, lane["plain_text"])
            self.ins += ins
            self.deletions += dels
            self.substitutions += subs
            for ref, hyp in alignment(turns, lane["turns"]):
                self.turn[self.tags.index(ref or "gap"), self.tags.index(hyp or "gap")] += 1

    @staticmethod
    def has_frame_labels(batch):
        return "floor_labels" in batch

    def score_frames(self, batch, index, out, row=0):
        """Score the valid prefix once, including the last short chunk."""
        if not self.has_frame_labels(batch):
            return
        frames = int(out["lengths"][row])
        scores = FrameScores()
        scores.add(out, row, frames)
        scores.finish(self, batch, index)

    def summary(self):
        errors = self.ins + self.deletions + self.substitutions
        ref = int(self.turn[:-1].sum())
        ins = int(self.turn[-1].sum())
        dels = int(self.turn[:, -1].sum())
        hits = int(self.turn.diag().sum())
        subs = ref - hits - dels
        turn = class_metrics(self.turn, TURN_CLASSES)
        turn.update(labels=list(self.tags), confusion=self.turn.tolist(),
                    insertions=ins, deletions=dels, substitutions=subs,
                    micro_f1_percent=percent(2 * hits, 2 * ref + ins - dels))
        floor = class_metrics(self.floor, ("self", "other"))
        floor.update(events=int(self.floor.sum()), accuracy_percent=percent(
            int(self.floor.diag().sum()), int(self.floor.sum())))
        return dict(windows=self.windows, decoded_lanes=self.decoded_lanes,
                    nonempty_text_lanes=self.nonempty_text_lanes, lanes_scored=self.lanes_scored,
                    reference_chars=self.reference_chars, character_errors=errors,
                    cer_percent=percent(errors, self.reference_chars),
                    I=self.ins, D=self.deletions, S=self.substitutions,
                    reference_tags=ref, tag_errors=ins + dels + subs,
                    tag_error_percent=percent(ins + dels + subs, ref),
                    turn=turn, floor=floor)


class FrameScores:
    """Buffer compact predictions for one recording, including every streamed frame."""

    def __init__(self):
        self.parts = []

    def add(self, out, row=0, frames=None):
        self.parts.append(out["floor_logits"][row, :, :frames].argmax(-1).T.byte())

    def finish(self, metrics, batch, index):
        if not self.parts:
            return
        pred = torch.cat(self.parts).cpu()
        self.parts.clear()
        n = len(pred)
        if "floor_labels" in batch:
            ref = batch["floor_labels"][index, :, :n].cpu().T
            metrics.floor += binary_counts(ref, pred[:len(ref)])
