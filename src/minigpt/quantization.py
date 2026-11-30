"""Quantization-aware training by fake quantization: BitNet b1.58 ternary, int8 and int4 weights.

`QuantLinear` keeps the fp32 "latent" weight as its only Parameter. The forward pass sees the
quantized weight; the backward pass treats the quantizer as the identity (straight-through
estimator, STE), so gradients and optimizer state live on the latent weights. Nothing here is
packed or faster than float: only quality (loss), the share of zeros and size in bits can be
measured, never speed or memory.

Sources. Ternary: BitNet b1.58 section 2, equations 1 to 3 (arXiv 2402.17764): one absmean
scale per weight matrix, gamma = mean(|W|), W~ = clip(round(W / (gamma + eps)), -1, 1), and the
forward weight is gamma * W~. Activations: the same section scales them to [-Q_b, Q_b] per token
(absmax, no zero point). int8/int4 are the usual symmetric per-output-channel absmax quantizers
(range +-127 / +-7, so zero is exact and the grid is symmetric). Differences from the paper:
BitLinear also normalises its input (SubLN); this module does not, so it adds no parameters and
the state_dict keys of the converted model are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHT_MODES = ("none", "ternary", "int8", "int4")
_QMAX = {"int8": 127, "int4": 7}
# Effective bits per weight: ternary carries log2(3) bits, the others use their integer grid.
_BITS = {"ternary": math.log2(3), "int8": 8.0, "int4": 4.0}
_EPS = 1e-5
# Linears that steer or mix rather than carry features stay float: MoE gate, mHC `dyn`, the head.
KEEP_FLOAT = ("lm_head", "router", "dyn")


class _STE(torch.autograd.Function):
    """Forward `fn(x)`, backward identity: exact quantized values, gradient to the latent."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
        return fn(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad, None


def quantize_weight(w: torch.Tensor, mode: str) -> torch.Tensor:
    """Quantize then dequantize `w` (out, in); no gradient. `mode` is ternary, int8 or int4."""
    if mode == "ternary":
        gamma = w.abs().mean()  # one scale per matrix
        return (w / (gamma + _EPS)).round().clamp(-1, 1) * gamma
    qmax = _QMAX[mode]
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(_EPS)  # per output channel
    return (w / scale).round().clamp(-qmax, qmax) * scale


def quantize_activation(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric absmax fake quantization per token (last dim), no gradient."""
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(_EPS)
    out: torch.Tensor = (x / scale).round().clamp(-qmax, qmax) * scale
    return out


class QuantLinear(nn.Linear):
    """`nn.Linear` whose forward uses fake-quantized weights and optionally 8-bit activations.

    Same Parameters (`weight`, `bias`) and state_dict keys as `nn.Linear`; the bias stays float.
    `mode="none"` leaves the weight float (activation quantization only).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mode: str = "ternary",
        activation_bits: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        check_mode(mode, activation_bits)
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.mode = mode
        self.activation_bits = activation_bits

    def quantized_weight(self) -> torch.Tensor:
        """The weight the forward pass uses (dequantized values, detached)."""
        w = self.weight.detach()
        return w if self.mode == "none" else quantize_weight(w, self.mode)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.mode == "none" else _STE.apply(self.weight, self._quant_weight)
        x = input
        if self.activation_bits:
            x = _STE.apply(x, self._quant_activation)
        return F.linear(x, w, self.bias)

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        return quantize_weight(w, self.mode)

    def _quant_activation(self, x: torch.Tensor) -> torch.Tensor:
        return quantize_activation(x, self.activation_bits)

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str, activation_bits: int = 0) -> QuantLinear:
        """Wrap `linear`'s own Parameters (no copy): the new module is allocated on `meta`."""
        with torch.device("meta"):
            q = cls(
                linear.in_features, linear.out_features, linear.bias is not None, mode,
                activation_bits,
            )  # fmt: skip
        q.weight = linear.weight
        if linear.bias is not None:
            q.bias = linear.bias
        q.train(linear.training)
        return q


def check_mode(mode: str, activation_bits: int) -> None:
    if mode not in WEIGHT_MODES:
        raise ValueError(f"weight_quant must be one of {WEIGHT_MODES}, got {mode!r}")
    if activation_bits not in (0, 8):
        raise ValueError(f"activation_bits must be 0 or 8, got {activation_bits!r}")


def quantize_linears(
    model: nn.Module, mode: str, activation_bits: int = 0, keep_float: tuple[str, ...] = KEEP_FLOAT
) -> nn.Module:
    """Replace each `nn.Linear` under `model.blocks` by a `QuantLinear`, in place; return `model`.

    The Parameters are reused (same objects, same state_dict names), so an optimizer built before
    or after sees the same tensors and a float checkpoint loads. Not converted: the embedding and
    any Linear whose weight is shared with one (the tied head), and Linears whose qualified name
    contains an entry of `keep_float`. `mode="none"` with `activation_bits=0` is a no-op.
    Calling it again re-configures existing QuantLinears.
    """
    check_mode(mode, activation_bits)
    if mode == "none" and activation_bits == 0:
        return model
    shared = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    found = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.startswith("blocks."):
            continue
        if id(module.weight) in shared or any(key in name for key in keep_float):
            continue
        found += 1
        if isinstance(module, QuantLinear):
            module.mode, module.activation_bits = mode, activation_bits
            continue
        parent, _, leaf = name.rpartition(".")
        quant = QuantLinear.from_linear(module, mode, activation_bits)
        setattr(model.get_submodule(parent), leaf, quant)
    if not found:
        raise ValueError("no nn.Linear under model.blocks to quantize")
    return model


@torch.no_grad()
def quant_stats(model: nn.Module) -> dict[str, float]:
    """Weights covered by QuantLinear: count, share of exact zeros after quantization, and size.

    `bits` is the idealised packed size of those weights (log2 3 per ternary weight), plus the
    float32 size of everything else, so two models compare at equal parameters but unequal bits.
    """
    layers = [m for m in model.modules() if isinstance(m, QuantLinear) and m.mode != "none"]
    quantized = {id(m.weight) for m in layers}
    zeros = sum(int((m.quantized_weight() == 0).sum()) for m in layers)
    count = sum(m.weight.numel() for m in layers)
    bits = sum(m.weight.numel() * _BITS[m.mode] for m in layers)
    bits += sum(32 * p.numel() for p in model.parameters() if id(p) not in quantized)
    return {"quantized_params": float(count), "zero_fraction": zeros / max(count, 1), "bits": bits}
