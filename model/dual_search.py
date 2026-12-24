"""Carry event features through the original packed RNN-T search routines."""

import torch
from torch import nn

from .beam_search import greedy_search_batch, modified_beam_search


class SearchJoiner(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def encoder_proj(self, packed):
        acoustic, event = packed.chunk(2, dim=-1)
        return torch.cat((self.model.joiner.encoder_proj(acoustic), event), dim=-1)

    def decoder_proj(self, prefix):
        return self.model.joiner.decoder_proj(prefix)

    def forward(self, encoder_out, decoder_out, project_input=False):
        assert not project_input
        acoustic = encoder_out[..., :decoder_out.size(-1)]
        event = encoder_out[..., decoder_out.size(-1):]
        logits = self.model.joiner(acoustic, decoder_out, project_input=False)
        return self.model.token_scores(logits, event, decoder_out)


def search(model, out, method, blank, beam=4):
    encoded = out["encoder_out"].flatten(0, 1)
    lengths = out["lengths"].repeat_interleave(2)
    event = out["event"].flatten(0, 1)
    if method == "ctc":
        scores = model.token_scores(model.ctc_output(encoded), event)
        tokens, times = [], []
        for row, n in zip(scores.argmax(-1), lengths.tolist()):
            ids, counts = row[:n].unique_consecutive(return_counts=True)
            keep = ids != blank
            tokens.append(ids[keep].tolist())
            times.append((counts.cumsum(0) - counts)[keep].tolist())
        return tokens, times
    wrapper = nn.Module()
    wrapper.decoder = model.decoder
    wrapper.joiner = SearchJoiner(model)
    model = wrapper
    encoded = torch.cat((encoded, event), dim=-1)
    if method == "modified_beam_search":
        result = modified_beam_search(model, encoded, lengths, beam=beam, return_timestamps=True)
    else:
        result = greedy_search_batch(model, encoded, lengths, return_timestamps=True)
    return result.hyps, result.timestamps
