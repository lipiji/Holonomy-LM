"""Order controls for fixed V7 tangent maps in either frame. No model calls."""

from __future__ import annotations

from collections.abc import Iterable

import torch


# About 72 MiB for one batch of 6x6 matrices in double precision. Chunk both
# trajectories and permutations so increasing the null sample count stays cheap.
_MAX_FACTORS = 262_144


def permutation_indices(length: int, repeats: int, seed: int) -> torch.Tensor:
    """Return independent uniform CPU permutations [repeats, length].

    Sampling is with replacement, including the original order. This matters
    for short prefixes. The model and caller's random streams are untouched.
    """
    if type(length) is not int or type(repeats) is not int or min(length, repeats) < 1:
        raise ValueError("length and repeats must be positive integers")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.stack([torch.randperm(length, generator=rng, device="cpu") for _ in range(repeats)])


def _reduce(factors: torch.Tensor, log_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced chronological product per row, rescaling each subtree once."""
    while factors.size(1) > 1:
        # Each step acts on the left. For an odd count carry the final (latest)
        # factor forward unchanged. Its scale is already in the row total.
        product = factors[:, 1::2] @ factors[:, :-1:2]
        scale = product.abs().amax(dim=(-2, -1))
        product.div_(scale[..., None, None])
        log_scale.add_(scale.log().sum(dim=1))
        if factors.size(1) % 2:
            product = torch.cat((product, factors[:, -1:]), dim=1)
        factors = product
    return factors[:, 0], log_scale


def _ftle(data: torch.Tensor, y: torch.Tensor | None, orders: torch.Tensor) -> torch.Tensor:
    """Evaluate the same set of orders on dense maps or paired vector factors."""
    n_orders, length = orders.shape
    B, _, N = data.shape[:3]
    lanes = max(1, _MAX_FACTORS // length)
    width = max(1, lanes // n_orders)
    products, logs = [], []
    trajectories = torch.arange(B * N, device=data.device)
    for idx in trajectories.split(width):
        # Gather [trajectories, length, ...] before promoting to double or
        # forming outer products, keeping even noncontiguous input chunked.
        b, n = idx // N, idx % N
        factors = data[b, :length, n].double()
        if y is not None:
            factors = factors.unsqueeze(-1) * y[b, :length, n].double().unsqueeze(-2)
            factors.diagonal(dim1=-2, dim2=-1).add_(1)
        scale = factors.abs().amax(dim=(-2, -1))
        factors = factors / scale[..., None, None]
        base = scale.log().sum(dim=1)
        for order in orders.split(lanes):
            ordered = factors.index_select(1, order.flatten()).view(-1, length, 6, 6)
            prod, total = _reduce(ordered, base.repeat_interleave(len(order)))
            products.append(prod)
            logs.append(total)
            del ordered

    product, total = torch.cat(products), torch.cat(logs)
    # A singular factor is legal, but an exactly zero product has log norm
    # -inf. Never feed invalid trajectory matrices to the SVD solver.
    if not (torch.isfinite(product).all() & torch.isfinite(total).all()).item():
        raise FloatingPointError(f"Nonfinite or zero tangent product at length {length}")
    rates = (total + torch.linalg.svdvals(product)[:, 0].log()) / length
    if not torch.isfinite(rates).all().item():
        raise FloatingPointError(f"Nonfinite FTLE at length {length}")
    return rates.view(B, N, n_orders)


def _prefixes(data, y, lengths, repeats, seed):
    T = data.shape[1]
    lengths = tuple(lengths)
    if (not lengths or any(type(n) is not int or not 1 <= n <= T for n in lengths)
            or len(set(lengths)) != len(lengths)):
        raise ValueError("Expected distinct integer prefix lengths in [1,T]")
    result = {}
    for length in lengths:
        shuffled = permutation_indices(length, repeats, seed)
        orders = torch.cat((torch.arange(length, device="cpu")[None], shuffled)).to(data.device)
        rates = _ftle(data, y, orders)
        result[length] = rates[..., 0], rates[..., 1:].permute(2, 0, 1)
    return result


@torch.no_grad()
def prefix_map_order_test(
    maps: torch.Tensor, lengths: Iterable[int], *, repeats: int, seed: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Return actual [B,N] and shuffled [repeats,B,N] FTLE of dense [B,T,N,6,6] maps.

    Each step is a complete map, e.g. D_t including its original rotation.
    The product follows chronological left multiplication. The same seed and
    length use exactly the same permutations as prefix_order_test. Shuffling
    before or after moving to a common frame generally gives different nulls.
    """
    if maps.ndim != 5 or maps.shape[-2:] != (6, 6) or not maps.numel() or not maps.is_floating_point():
        raise ValueError("Expected floating [B,T,N,6,6] maps")
    return _prefixes(maps, None, lengths, repeats, seed)


@torch.no_grad()
def prefix_order_test(
    x: torch.Tensor, y: torch.Tensor, lengths: Iterable[int], *, repeats: int, seed: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Return actual [B,N] and shuffled [repeats,B,N] FTLE for each prefix.

    x,y are [B,T,N,6] factors in one common frame. Each shuffle reorders
    the complete maps I + x_t y_t^T of that prefix only. All samples and
    blocks receive the same time order per draw for paired comparisons.
    This tests order dependence of a fixed linearization, without running
    shuffled tokens or recomputing model states. Outputs are FP64.
    """
    if (x.shape != y.shape or x.ndim != 4 or x.size(-1) != 6 or not x.numel()
            or x.device != y.device or not x.is_floating_point() or not y.is_floating_point()):
        raise ValueError("Expected matching floating [B,T,N,6] factors on one device")
    return _prefixes(x, y, lengths, repeats, seed)
