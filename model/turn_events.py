"""Commit stable per-lane Turn tokens in encoder order."""

from dataprocessing.preparedata import SUBSTANTIVE_TURNS, TURN_CLASSES


class PrefixEvents:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.turns = {tokenizer.piece_to_id(f"<{tag}>"): tag for tag in TURN_CLASSES}
        self.words = [[], []]
        self.last_tag = [None, None]
        self.floor = None
        self.count = 0
        self.ready = []

    def observe_turns(self, time_ms, tokens, floor_probs, available_ms, frame):
        """Consume both tracks together so simultaneous events see the same holder."""
        events = []
        for channel, token in enumerate(tokens):
            if token is None:
                continue
            words = self.words[channel]
            if token not in self.turns:
                words.append(token)
                continue
            # A blank frame permits another identical event, even across packets.
            previous = self.last_tag[channel]
            self.last_tag[channel] = (frame, token)
            if not words and previous in ((frame - 1, token), (frame, token)):
                continue
            turn = self.turns[token]
            text = self.tokenizer.decode([words])[0] if words else ""
            words.clear()
            own, other = floor_probs[channel]
            submit = turn in SUBSTANTIVE_TURNS
            self.count += 1
            events.append(dict(
                event_id=self.count, speaker="AB"[channel], turn_state=turn,
                end_ms=time_ms, tag_frame_ms=time_ms, tag_emitted_ms=available_ms,
                segment_text=text, text=text, emit_asr=submit, asr_delta=text if submit else "",
                event_type="main" if submit else "feedback",
                floor_probs=dict(A=other, B=own) if channel else dict(A=own, B=other),
            ))
        owners = [e["speaker"] for e in events if e["emit_asr"]]
        if owners:
            self.floor = owners[0] if len(owners) == 1 else None
        for event in events:
            event.update(floor_holder=self.floor, floor_conflict=len(owners) > 1)
        self.ready.extend(events)

    def commit(self, now):
        """Unclosed text stays visible in the lane transcript, including at EOF."""
        events, self.ready = self.ready, []
        for event in events:
            event["emitted_ms"] = now
        return events
