"""Causal self-attention on unpadded [batch, heads, length, width] inputs."""
import numpy as np

BLOCK = 64
LENGTHS = (128, 256, 512, 1024)
WINDOWS = (64, 128, 256, 512)
MODES = (0, *WINDOWS)  # 0 denotes Full


def _attend(q, k, v, keep, scale):
    scores = (q @ k.swapaxes(-1, -2)) * scale
    if isinstance(scores, np.ndarray):
        scores[..., ~keep] = -np.inf
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
    else:
        scores.masked_fill_(~keep, -float("inf"))
        weights = scores.softmax(dim=-1)
    return weights @ v


def attention(q, k, v, window=0, *, reference=False, scale=None):
    """Window includes the current token. The dense local path is test-only."""
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4 or window < 0:
        raise ValueError("Expected matching unpadded Q/K/V and nonnegative window")
    n, d = q.shape[-2:]
    scale = d ** -0.5 if scale is None else scale
    if isinstance(q, np.ndarray):
        positions = np.arange(n)
    else:
        import torch
        positions = torch.arange(n, device=q.device)
    if not window or reference:
        distance = positions[:, None] - positions
        keep = distance >= 0
        if window:
            keep &= distance < window
        return _attend(q, k, v, keep, scale)

    output = np.empty_like(q) if isinstance(q, np.ndarray) else q.new_empty(q.shape)
    for start in range(0, n, BLOCK):
        stop = min(start + BLOCK, n)
        # Union of all visible key intervals for these queries.
        left = max(0, start - window + 1)
        rows = positions[start:stop, None]
        cols = positions[left:stop]
        keep = (cols <= rows) & (cols > rows - window)
        output[..., start:stop, :] = _attend(
            q[..., start:stop, :], k[..., left:stop, :], v[..., left:stop, :], keep, scale
        )
    return output
