"""Confirm timestamped Turn tags and boundary peaks on a shared audio clock."""

from collections import deque
from dataclasses import dataclass, field
from itertools import groupby

from dataprocessing.preparedata import LANE_TAGS, SUBSTANTIVE_TURNS


@dataclass
class LaneEvents:
    peak: tuple | None = None
    previous_prob: float = 0.0
    peaks: deque = field(default_factory=deque)
    tags: deque = field(default_factory=deque)
    words: deque = field(default_factory=deque)
    end_ms: int = -1
    last_tag: tuple | None = None
    timed_out: deque = field(default_factory=deque)


class TurnEvents:
    def __init__(self, tokenizer, match_ms=200, threshold=0.5, boundary_delay_ms=0):
        if match_ms <= 0 or not 0 < threshold < 1 or boundary_delay_ms < 0:
            raise ValueError("Invalid Turn matching window, boundary threshold or training delay")
        self.tokenizer = tokenizer
        self.tag_ids = {tokenizer.piece_to_id(tag): tag[1:-1] for tag in LANE_TAGS
                        if tokenizer.id_to_piece(tokenizer.piece_to_id(tag)) == tag}
        self.lanes = (LaneEvents(), LaneEvents())
        self.match_ms = match_ms
        self.threshold = threshold
        self.boundary_delay_ms = round(boundary_delay_ms)
        self.ready = []
        self.floor = None
        self.committed_end = -1
        self.count = 0

    def _close(self, lane, channel, end, cutoff, tag, source, tag_available=None):
        words = []
        while lane.words and lane.words[0][0] <= cutoff:
            words.append(lane.words.popleft()[1])
        if (source == "tag" and not words and lane.last_tag is not None
                and tag == lane.last_tag[1] and end - lane.last_tag[0] <= self.match_ms):
            return
        if source in ("matched", "tag"):
            lane.last_tag = (end, tag)
        text = self.tokenizer.decode([words])[0] if words else ""
        self.ready.append(dict(speaker="AB"[channel], end_ms=end, turn_state=tag,
                               text=text, boundary_source=source,
                               tag_frame_ms=cutoff if tag_available is not None else None,
                               tag_emitted_ms=tag_available))
        lane.end_ms = max(end, lane.end_ms)

    def _settle(self, lane, channel, now, final):
        while lane.peaks or lane.tags:
            peak = lane.peaks[0] if lane.peaks else None
            tag = lane.tags[0] if lane.tags else None
            if tag is not None and (peak is None or peak >= tag[0] - self.match_ms):
                if not final and now < tag[0] + self.match_ms + 40:
                    break
                time, turn, available = lane.tags.popleft()
                candidates = [p for p in lane.peaks if abs(p - time) <= self.match_ms]
                if candidates:
                    end = min(candidates, key=lambda p: (abs(p - time), p))
                    # A skipped earlier peak has no matching earlier tag.
                    while lane.peaks[0] < end:
                        skipped = lane.peaks.popleft()
                        self._close(lane, channel, skipped, skipped, None, "boundary")
                    lane.peaks.popleft()
                    self._close(lane, channel, end, time, turn, "matched", available)
                elif (lane.timed_out and 0 <= time - lane.timed_out[-1] <= 3 * self.match_ms
                      and not any(start > lane.timed_out[-1] for start, _ in lane.words)):
                    self._close(lane, channel, lane.timed_out.pop(), time, turn, "late_tag", available)
                    self.ready[-1]["late"] = True
                else:
                    self._close(lane, channel, time, time, turn, "tag", available)
                continue
            if not final and now < peak + 2 * self.match_ms:
                break
            lane.peaks.popleft()
            lane.timed_out.append(peak)
            self._close(lane, channel, peak, peak, None, "boundary")

    def observe(self, time_ms, boundary_probs, tokens, available_ms=None):
        """Consume one immutable encoder step, in timestamp order on both lanes."""
        for channel, (lane, prob, token) in enumerate(zip(self.lanes, boundary_probs, tokens)):
            if lane.peak is not None and prob < lane.peak[1]:
                end = max(0, lane.peak[0] - self.boundary_delay_ms)
                if end > lane.end_ms:
                    lane.peaks.append(end)
                lane.peak = None
            if prob >= self.threshold and prob > lane.previous_prob:
                lane.peak = (time_ms, prob)
            lane.previous_prob = prob
            while lane.timed_out and time_ms - lane.timed_out[0] > 4 * self.match_ms + 40:
                lane.timed_out.popleft()
            tag = self.tag_ids.get(token)
            if tag is not None:
                self._settle(lane, channel, time_ms, False)
                lane.tags.append((time_ms, None if tag == "seg" else tag,
                                  time_ms if available_ms is None else available_ms))
            elif token is not None:
                lane.words.append((time_ms, token))
            self._settle(lane, channel, time_ms, False)

    def commit(self, now, final=False):
        """Return each event once, in acoustic order within the confirmation window."""
        if final:
            for channel, lane in enumerate(self.lanes):
                if lane.peak is not None:
                    end = max(0, lane.peak[0] - self.boundary_delay_ms)
                    if end > lane.end_ms:
                        lane.peaks.append(end)
                    lane.peak = None
                self._settle(lane, channel, now, True)
                if lane.words:
                    self._close(lane, channel, now, now, None, "eof")
        watermark = now if final else now - 2 * self.match_ms - self.boundary_delay_ms - 40
        events = sorted((e for e in self.ready if e["end_ms"] <= watermark),
                        key=lambda event: event["end_ms"])
        self.ready = [e for e in self.ready if e["end_ms"] > watermark]
        for end, items in groupby(events, key=lambda event: event["end_ms"]):
            group = list(items)
            late = end <= self.committed_end
            main = {e["speaker"] for e in group if e["turn_state"] in SUBSTANTIVE_TURNS
                    and not e.get("late")}
            conflict = len(main) > 1 and not late
            if main and not late:
                self.floor = None if conflict else next(iter(main))
            for event in group:
                self.count += 1
                event_late = late or event.get("late", False)
                submit = not event_late and event["turn_state"] in SUBSTANTIVE_TURNS
                event_type = ("main" if submit else
                              "feedback" if event["turn_state"] == "backchannel" else "unresolved")
                event.update(event_id=self.count, emitted_ms=now, floor_holder=self.floor,
                             floor_conflict=conflict, late=event_late, emit_asr=submit,
                             event_type=event_type,
                             low_confidence=event["boundary_source"] != "matched"
                             or event["turn_state"] is None,
                             asr_delta=event["text"] if submit else "")
            self.committed_end = max(self.committed_end, end)
        return events
