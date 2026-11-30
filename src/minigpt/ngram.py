"""Hashed bigram and trigram embeddings (sketch of DeepSeek Engram, arXiv 2601.07372).

Row for the n-gram ending at t: Horner hash h = (h * M + id + 1) mod (2^31 - 1) over the
n ids, then (h * SALT) mod buckets. Every product stays below 2^62, so int64 never overflows
for ids < 2^31 and the rows are identical on every device. Distinct n-grams may collide;
collisions are deterministic. Positions without n-1 earlier ids contribute exactly zero.
Simplification of Engram: one head per order and no hidden-state gate (the caller may gate).
Parameters 2 * buckets * D; compute is two gathers and an add per token (no matmul FLOPs).
"""

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

PRIME = 2**31 - 1
MULTIPLIERS = (1_000_003, 1_103_515_245)  # bigram, trigram; each < 2^31
SALTS = (2_654_435_761 % PRIME, 40_503)
MAX_VOCAB = 2**31 - 1


def hash_rows(
    tokens: Sequence[torch.Tensor], multiplier: int, salt: int, buckets: int
) -> torch.Tensor:
    """Table rows for the n-gram (tokens[0], ..., tokens[-1]); int64 ids in [0, 2^31 - 1)."""
    h = tokens[0] + 1
    for t in tokens[1:]:
        h = (h * multiplier + t + 1) % PRIME
    return (h * salt) % buckets


class NgramEmbedding(nn.Module):
    """Additive embedding: table2[hash(id[t-1], id[t])] + table3[hash(id[t-2..t])]."""

    def __init__(self, vocab_size: int, d_model: int, buckets: int) -> None:
        super().__init__()
        if not 1 <= vocab_size <= MAX_VOCAB or d_model < 1 or buckets < 1:
            raise ValueError("need 1 <= vocab_size < 2^31, d_model >= 1, buckets >= 1")
        self.buckets = buckets
        self.bigram = nn.Embedding(buckets, d_model)
        self.trigram = nn.Embedding(buckets, d_model)
        for table in (self.bigram, self.trigram):
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, ids: torch.Tensor, prefix: torch.Tensor | None = None) -> torch.Tensor:
        """ids (B, T) in [0, vocab_size); prefix (B, p <= 2) are the p ids just before ids[:, 0]
        (all ids so far if fewer than 2 exist), making chunked and incremental calls equal."""
        if ids.dim() != 2 or ids.dtype.is_floating_point or ids.dtype == torch.bool:
            raise ValueError(f"ids must be integer (B, T), got {ids.dtype} {tuple(ids.shape)}")
        ids = ids.long()
        p = 0
        if prefix is not None:
            if prefix.dim() != 2 or prefix.shape[0] != ids.shape[0] or prefix.shape[1] > 2:
                raise ValueError(f"prefix must be (B, <= 2), got {tuple(prefix.shape)}")
            if prefix.dtype.is_floating_point or prefix.dtype == torch.bool:
                raise ValueError(f"prefix must be integer, got {prefix.dtype}")
            p = prefix.shape[1]
            ids_all = torch.cat([prefix.long(), ids], dim=1)
        else:
            ids_all = ids
        t = ids.shape[1]
        padded = F.pad(ids_all, (2 - p, 0))  # (B, T + 2); padded slots are masked below
        cur, prev, prev2 = padded[:, 2:], padded[:, 1:-1], padded[:, :-2]
        rows2 = hash_rows((prev, cur), MULTIPLIERS[0], SALTS[0], self.buckets)
        rows3 = hash_rows((prev2, prev, cur), MULTIPLIERS[1], SALTS[1], self.buckets)
        skip2, skip3 = min(max(1 - p, 0), t), min(2 - p, t)  # positions lacking history
        out2 = F.pad(self.bigram(rows2[:, skip2:]), (0, 0, skip2, 0))
        return out2 + F.pad(self.trigram(rows3[:, skip3:]), (0, 0, skip3, 0))
