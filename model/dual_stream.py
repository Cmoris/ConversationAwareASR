"""Session-local state for continuous two-channel decoding."""

import numpy as np
import torch
from lhotse import Fbank, FbankConfig

from dataprocessing.annotate_vad_vap import VAP_WEIGHTS
from .turn_events import PrefixEvents


class StreamingFbank:
    """Reproduce the training Fbank frame grid using only arrived 16 kHz audio."""

    shift = 160
    length = 400
    left = (length - shift) // 2

    def __init__(self):
        self.extractor = Fbank(FbankConfig(num_mel_bins=80, snip_edges=True, dither=0.0))
        self.samples = np.empty((2, 0), dtype=np.float32)
        self.total = self.frames = 0
        self.started = False

    def push(self, samples, final=False):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[0] != 2:
            raise ValueError("Expected paired 16 kHz samples with shape (2, samples)")
        self.total += samples.shape[1]
        self.samples = np.concatenate((self.samples, samples), axis=1)
        if not self.started and self.total and (self.total >= self.left or final):
            self.samples = np.pad(self.samples, ((0, 0), (self.left, 0)), mode="symmetric")
            self.started = True
        if not self.started:
            return np.empty((2, 0, 80), dtype=np.float32)
        if final:
            remaining = (self.total + self.shift // 2) // self.shift - self.frames
            if remaining > 0:
                needed = self.length + (remaining - 1) * self.shift
                self.samples = np.pad(self.samples, ((0, 0), (0, max(
                    0, needed - self.samples.shape[1]))), mode="symmetric")
        count = max(0, 1 + (self.samples.shape[1] - self.length) // self.shift)
        if not count:
            return np.empty((2, 0, 80), dtype=np.float32)
        features = np.stack([self.extractor.extract(lane, 16000) for lane in self.samples])
        self.samples = self.samples[:, count * self.shift:].copy()
        self.frames += count
        return features


class StreamRecognition:
    """Incremental CTC collapse or one-symbol-per-frame RNN-T greedy decoding."""

    def __init__(self, model, tokenizer, method, blank_id, first_ms, frame_sink=None):
        self.model = model
        self.method = method
        self.blank = blank_id
        self.previous = [blank_id, blank_id]
        self.context = None
        self.decoder_out = None
        self.first_ms = first_ms
        self.frame_sink = frame_sink
        self.frames = 0
        self.dialogue_state = None
        self.events = PrefixEvents(tokenizer)
        self.activity = None
        device = next(model.parameters()).device
        codes = torch.arange(256, device=device)
        bits = torch.as_tensor(VAP_WEIGHTS, device=device)
        self.vap_bits = ((codes[:, None] & bits) != 0).float()

    def _tokens(self, lanes, event):
        if self.method == "ctc":
            scores = self.model.token_scores(self.model.ctc_output(lanes), event)
            for pair in scores.argmax(-1).T.tolist():
                emitted = [tok if tok != self.blank and tok != prev else None
                           for tok, prev in zip(pair, self.previous)]
                self.previous = pair
                yield emitted
            return
        model = self.model
        if self.context is None:
            self.context = lanes.new_full((2, model.decoder.context_size), -1, dtype=torch.long)
            self.context[:, -1] = self.blank
        projected = model.joiner.encoder_proj(lanes)
        for t, frame in enumerate(projected.unbind(1)):
            if self.decoder_out is None:
                self.decoder_out = model.joiner.decoder_proj(
                    model.decoder(self.context, need_pad=False)).squeeze(1)
            logits = model.joiner(frame, self.decoder_out, project_input=False)
            logits = model.token_scores(logits, event[:, t], self.decoder_out)
            ids = logits.argmax(-1)
            where = ids != self.blank
            if where.any():
                updated = torch.cat((self.context[:, 1:], ids[:, None]), dim=1)
                self.context = torch.where(where[:, None], updated, self.context)
                self.decoder_out = None
            yield [None if tok == self.blank else tok for tok in ids.tolist()]

    def advance(self, encoded, available_ms):
        out, self.dialogue_state = self.model.stream_dialogue(encoded, self.dialogue_state)
        if self.frame_sink is not None:
            self.frame_sink(out)
        vap = out["vap_logits"][0, -1].float().softmax(-1) @ self.vap_bits
        activity_time = min(available_ms, round(self.first_ms + (self.frames + encoded.size(2) - 1) * 40))
        self.activity = dict(time_ms=activity_time, vad=out["vad_logits"][0, :, -1].sigmoid().tolist(),
                             vap=vap.reshape(2, 4).tolist())
        new_tokens = [[], []]
        event = out["event"][0]
        floors = out["floor_logits"][0].float().softmax(-1).transpose(0, 1).tolist()
        for t, tokens in enumerate(self._tokens(out["encoder_out"][0], event)):
            time = min(available_ms, round(self.first_ms + self.frames * 40))
            self.frames += 1
            self.events.observe_turns(time, tokens, floors[t], available_ms, self.frames - 1)
            for lane, token in zip(new_tokens, tokens):
                if token is not None:
                    lane.append(token)
        return new_tokens

    def commit(self, available_ms):
        events = self.events.commit(available_ms)
        return dict(events=events, asr_delta="".join(e["asr_delta"] for e in events),
                    floor_holder=self.events.floor,
                    activity=self.activity)


def acoustic_caches(model, encoder_type, device):
    """Initialize one synchronized two-lane frontend and encoder state."""
    if encoder_type == "zipformer":
        return model.encoder_embed.get_init_states(2, device), model.encoder.get_init_states(2, device)
    return model.encoder_embed.get_init_cache(2, device), model.encoder.get_init_caches(2, device)


class StrictStreamingSession:
    """Push audio packets into one causal encoder session on a 40 ms output grid."""

    def __init__(self, model, tokenizer, params, method=None, frame_sink=None):
        if method is None:
            method = "greedy_search" if model.use_transducer else "ctc"
        if not params.get("strict_streaming") or method not in ("ctc", "greedy_search"):
            raise ValueError("A strict checkpoint and an incremental decoder are required")
        self.model = model
        self.fbank = StreamingFbank()
        self.left = int(params.left_context_frames)
        self.device = next(model.parameters()).device
        self.frontend_cache, self.encoder_cache = acoustic_caches(model, params.encoder_type, self.device)
        self.recognition = StreamRecognition(
            model, tokenizer, method, params.blank_id, 117.5, frame_sink)
        self.offset = 0
        self.features = torch.empty(2, 0, 80, device=self.device)
        self.closed = False
        self.clock_ms = 0

    @torch.inference_mode()
    def push_audio(self, samples, final=False, start_sample=None):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[0] != 2:
            raise ValueError("Expected paired 16 kHz samples with shape (2, samples)")
        if start_sample is not None:
            consumed = self.fbank.total
            end = start_sample + samples.shape[1]
            if start_sample < 0:
                raise ValueError("Audio packet offsets must be nonnegative")
            if (start_sample < consumed or self.closed) and end <= consumed:
                return dict(final=self.closed, emitted_ms=self.clock_ms, token_deltas=[[], []],
                            events=[], asr_delta="", activity=self.recognition.activity,
                            floor_holder=self.recognition.events.floor)
            if start_sample != consumed:
                raise ValueError("Audio packets must be contiguous")
        if self.closed:
            raise RuntimeError("Cannot push to a finished session")
        features = self.fbank.push(samples, final)
        return self.push_features(features, round(self.fbank.total / 16), final)

    @torch.inference_mode()
    def push_features(self, features, available_ms, final=False):
        if self.closed or available_ms < self.clock_ms:
            raise ValueError("Feature packets must be in order on an open session")
        self.clock_ms = available_ms
        self.features = torch.cat((self.features, torch.as_tensor(features, device=self.device)), dim=1)
        tokens = [[], []]
        while self.features.size(1) >= (9 if final else 11):
            size = min(2, (self.features.size(1) - 7) // 2)
            window = 2 * size + 7
            embedded, _, self.frontend_cache = self.model.encoder_embed.streaming_forward(
                self.features[:, :window], torch.full((2,), window, device=self.device),
                self.frontend_cache)
            mask = torch.arange(-self.left, size, device=self.device) < -self.offset
            out, lengths, self.encoder_cache = self.model.encoder.streaming_forward(
                embedded.transpose(0, 1), torch.full((2,), size, device=self.device),
                self.encoder_cache, mask.expand(2, -1), position_offset=self.offset)
            self.features = self.features[:, 2 * size:].contiguous()
            self.offset += size
            for lane, emitted in zip(tokens, self.recognition.advance(
                    out[:int(lengths[0])].transpose(0, 1).unsqueeze(0), available_ms)):
                lane.extend(emitted)
        self.closed = final
        result = self.recognition.commit(available_ms)
        return dict(result, final=final, emitted_ms=available_ms, token_deltas=tokens)
