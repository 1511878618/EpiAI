import torch

from EpiAI._compat import legacy_keywords


class TriangularCausalMask:
    @legacy_keywords(B="batch_size", L="length")
    def __init__(self, batch_size, length, device="cpu"):
        mask_shape = [batch_size, 1, length, length]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class ProbMask:
    @legacy_keywords(B="batch_size", H="num_heads", L="length")
    def __init__(self, batch_size, num_heads, length, index, scores, device="cpu"):
        _mask = torch.ones(length, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(batch_size, num_heads, length, scores.shape[-1])
        indicator = _mask_ex[
            torch.arange(batch_size)[:, None, None],
            torch.arange(num_heads)[None, :, None],
            index,
            :,
        ].to(device)
        self._mask = indicator.view(scores.shape).to(device)

    @property
    def mask(self):
        return self._mask
