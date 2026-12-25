"""Corpus metrics for paired offline and incremental ASR decoding."""

import re
from functools import lru_cache

import torch

from dataprocessing.annotate_vad_vap import IGNORE, VAP_EDGES, VAP_WEIGHTS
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


def binary_metrics(matrix):
    """Rows are references, columns predictions. Class one is positive."""
    (tn, fp), (fn, tp) = matrix.tolist()
    return dict(positive=tp + fn, negative=tn + fp, TP=tp, FP=fp, FN=fn, TN=tn,
                accuracy_percent=percent(tp + tn, tp + tn + fp + fn),
                precision_percent=percent(tp, tp + fp), recall_percent=percent(tp, tp + fn),
                f1_percent=percent(2 * tp, 2 * tp + fp + fn),
                miss_percent=percent(fn, tp + fn), false_alarm_percent=percent(fp, tn + fp))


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
        self.vad = torch.zeros(2, 2, 2, dtype=torch.long)
        self.vap = torch.zeros(2, 4, 2, 2, dtype=torch.long)
        self.vap_correct = self.vap_frames = 0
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
        return any(key in batch for key in ("vad_labels", "vap_labels", "floor_labels"))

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
        vad = binary_metrics(self.vad.sum(0))
        vad["by_lane"] = {lane: binary_metrics(m) for lane, m in zip("AB", self.vad)}
        vap = binary_metrics(self.vap.sum((0, 1)))
        bins = [f"{lo * 10}-{hi * 10}ms" for lo, hi in zip(VAP_EDGES, VAP_EDGES[1:])]
        vap.update(frames=self.vap_frames, joint_correct=self.vap_correct,
                   joint_accuracy_percent=percent(self.vap_correct, self.vap_frames),
                   by_lane={lane: {name: binary_metrics(m) for name, m in zip(bins, stack)}
                            for lane, stack in zip("AB", self.vap)})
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
                    turn=turn, vad=vad, vap=vap, floor=floor)


@lru_cache(maxsize=4)
def vap_bits(device):
    weights = torch.as_tensor(VAP_WEIGHTS, device=device)
    return ((torch.arange(256, device=device)[:, None] & weights) != 0).float()


class FrameScores:
    """Buffer compact predictions for one recording, including every streamed frame."""

    def __init__(self):
        self.parts = []

    def add(self, out, row=0, frames=None):
        vad = out["vad_logits"][row, :, :frames].T >= 0
        vap = out["vap_logits"][row, :frames].float()
        floor = out["floor_logits"][row, :, :frames].argmax(-1).T
        active = (vap.softmax(-1) @ vap_bits(vap.device)) >= 0.5
        self.parts.append(torch.cat((vad, floor, vap.argmax(-1, keepdim=True), active), dim=1).byte())

    def finish(self, metrics, batch, index):
        if not self.parts:
            return
        pred = torch.cat(self.parts).cpu()
        self.parts.clear()
        n = len(pred)
        if "vad_labels" in batch:
            ref = batch["vad_labels"][index, :, :n].cpu()
            for c in range(2):
                metrics.vad[c] += binary_counts(ref[c], pred[:ref.size(1), c])
        if "floor_labels" in batch:
            ref = batch["floor_labels"][index, :, :n].cpu().T
            metrics.floor += binary_counts(ref, pred[:len(ref), 2:4])
        if "vap_labels" in batch:
            ref = batch["vap_labels"][index, :n].cpu()
            valid = ref != IGNORE
            codes = ref[valid]
            valid_pred = pred[:len(ref)][valid]
            metrics.vap_frames += len(codes)
            metrics.vap_correct += int((valid_pred[:, 4] == codes).sum())
            targets = (codes[:, None] & torch.as_tensor(VAP_WEIGHTS)) != 0
            for bit in range(8):
                metrics.vap[bit // 4, bit % 4] += binary_counts(targets[:, bit], valid_pred[:, 5+bit])
