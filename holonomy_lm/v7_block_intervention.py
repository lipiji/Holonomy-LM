"""Temporary block-level feedback ablations for paired V7-C checkpoint replays."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
import re

import torch
from torch import nn


def _checked_pairs(blocks: Iterable[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    seen = set()
    for layer, block in blocks:
        if type(layer) is not int or type(block) is not int or layer < 1 or block < 0:
            raise ValueError("Expected a 1-based layer and a 0-based block")
        if (layer, block) in seen:
            raise ValueError(f"Duplicate V7 block {layer}:{block}")
        seen.add((layer, block))
        yield layer, block


def parse_block_spec(spec: str) -> list[tuple[int, int]]:
    """Parse '3:20,7:23' or an empty/clean control; model bounds are checked at replay."""
    if spec.strip() in ("", "clean"):
        return []
    pairs = []
    for item in spec.split(","):
        match = re.fullmatch(r"([0-9]+):([0-9]+)", item.strip())
        if match is None:
            raise ValueError(f"Expected LAYER:BLOCK, got {item!r}")
        pairs.append((int(match[1]), int(match[2])))
    return list(_checked_pairs(pairs))


@contextmanager
def mask_v7_feedback(raw: nn.Module, blocks: Iterable[tuple[int, int]]) -> Iterator[None]:
    """Zero selected gamma outputs for all tokens while keeping exact scan derivatives.

    Layers are 1-based and block indices are 0-based over the flattened rotation
    heads. Use the unwrapped model. The empty control installs no hooks.
    """
    grouped = {}
    for layer, block in _checked_pairs(blocks):
        if layer > len(raw.layers):
            raise ValueError(f"Layer {layer} outside model with {len(raw.layers)} layers")
        mixer = raw.layers[layer - 1].mixer
        if getattr(mixer, "closed_loop_mode", None) != "closed_loop_c":
            raise ValueError(f"Layer {layer} is not a V7 closed-loop layer")
        proj = mixer.cl_gamma_proj
        if block >= proj.out_features:
            raise ValueError(f"Block {block} outside layer {layer} with {proj.out_features} blocks")
        grouped.setdefault(proj, []).append(block)

    with ExitStack() as stack:
        for proj, indices in grouped.items():
            mask = torch.zeros(proj.out_features, device=proj.weight.device, dtype=torch.bool)
            mask[indices] = True

            def disable(module, inputs, output, mask=mask):
                # Out-of-place so the projected feedback keeps its original
                # gradient on other blocks, and zero derivative on muted ones.
                return output.masked_fill(mask, 0)

            # Observers must see the exact gamma consumed by the scan.
            handle = proj.register_forward_hook(disable, prepend=True)
            stack.callback(handle.remove)
        yield
