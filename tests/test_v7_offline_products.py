"""Numerical checks of the fixed-trajectory prefix and order controls."""

import math

import pytest
import torch

from holonomy_lm.offline import products


def _direct(factors, order):
    p = torch.eye(6, dtype=torch.double)
    for t in order:
        p = factors[:, t] @ p
    return torch.linalg.matrix_norm(p, ord=2).log() / len(order)


@pytest.mark.parametrize("limit", [9, 72, 262_144])
def test_prefix_and_shuffles_match_direct_chronological_products(limit, monkeypatch):
    # Force both trajectory chunking and permutation chunking, including the
    # case of fewer available lanes than orders for one trajectory.
    monkeypatch.setattr(products, "_MAX_FACTORS", limit)
    rng = torch.Generator().manual_seed(67)
    x, y = (torch.randn(2, 11, 3, 6, generator=rng) * 0.32 for _ in range(2))
    x.requires_grad_(True)
    factors = torch.eye(6, dtype=torch.double) + x.detach().double()[..., None] * y.double()[..., None, :]
    lengths = [9, 1, 2, 5, 8, 11]
    state = torch.get_rng_state().clone()
    result = products.prefix_order_test(x, y, lengths, repeats=4, seed=32)
    assert torch.equal(torch.get_rng_state(), state)
    assert list(result) == lengths
    for length, (actual, shuffled) in result.items():
        assert actual.shape == (2, 3) and shuffled.shape == (4, 2, 3)
        assert not actual.requires_grad and not shuffled.requires_grad
        torch.testing.assert_close(actual, _direct(factors, range(length)))
        orders = products.permutation_indices(length, 4, 32)
        assert torch.equal(orders.sort(dim=1).values, torch.arange(length).expand_as(orders))
        for j, order in enumerate(orders):
            torch.testing.assert_close(shuffled[j], _direct(factors, order))


@pytest.mark.parametrize("limit", [9, 72, 262_144])
def test_dense_map_orders_match_direct_products_without_mutating_inputs(limit, monkeypatch):
    monkeypatch.setattr(products, "_MAX_FACTORS", limit)
    rng = torch.Generator().manual_seed(91)
    noise = torch.randn(2, 9, 3, 6, 6, generator=rng, dtype=torch.double)
    maps = (torch.eye(6) + 0.2 * noise).mT.requires_grad_(True)
    original = maps.detach().clone()
    kwargs = dict(repeats=4, seed=32)
    result = products.prefix_map_order_test(maps, [1, 8, 9], **kwargs)
    assert torch.equal(maps, original)
    for length, (actual, shuffled) in result.items():
        assert not actual.requires_grad and not shuffled.requires_grad
        torch.testing.assert_close(actual, _direct(original, range(length)))
        for j, order in enumerate(products.permutation_indices(length, **kwargs)):
            torch.testing.assert_close(shuffled[j], _direct(original, order))


def test_moving_frames_preserve_ordered_ftle_but_change_permutation_null():
    rng = torch.Generator().manual_seed(431)
    x, y = (torch.randn(2, 11, 3, 6, generator=rng, dtype=torch.double) * .4 for _ in range(2))
    maps = torch.eye(6) + x[..., None] * y[..., None, :]
    basis = torch.linalg.qr(torch.randn(2, 12, 3, 6, 6, generator=rng, dtype=torch.double)).Q
    raw = basis[:, 1:] @ maps @ basis[:, :-1].mT
    torch.testing.assert_close(torch.linalg.svdvals(raw), torch.linalg.svdvals(maps))
    kwargs = dict(lengths=[5, 11], repeats=5, seed=68)
    common = products.prefix_order_test(x, y, **kwargs)
    dense = products.prefix_map_order_test(maps, **kwargs)
    moving = products.prefix_map_order_test(raw, **kwargs)
    for length, (actual, shuffled) in common.items():
        torch.testing.assert_close(dense[length], (actual, shuffled))
        torch.testing.assert_close(moving[length][0], actual)
        assert (moving[length][1] - shuffled).abs().max() > 1e-3


def test_shuffling_preserves_local_spectra_and_uses_no_future_tokens():
    rng = torch.Generator().manual_seed(21)
    x, y = (torch.randn(1, 16, 2, 6, generator=rng, dtype=torch.double) * .5 for _ in range(2))
    kwargs = dict(repeats=7, seed=43)
    ref = products.prefix_order_test(x, y, [7, 16], **kwargs)[7]
    x[:, 7:] *= 12
    y[:, 7:] *= -4
    result = products.prefix_order_test(x, y, [7], **kwargs)[7]
    for a, b in zip(ref, result):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    orders = products.permutation_indices(7, **kwargs)
    assert not torch.equal(orders, products.permutation_indices(7, 7, 44))
    maps = torch.eye(6) + x[:, :7, ..., None] * y[:, :7, ..., None, :]
    local = torch.linalg.svdvals(maps)
    for order in orders:
        torch.testing.assert_close(torch.linalg.svdvals(maps[:, order]).sort(1).values, local.sort(1).values)
    assert (result[1] - result[0]).abs().max() > 1e-3


def test_long_shears_have_identical_local_stretch_and_different_order_effects():
    n = 1024
    e, f = torch.eye(6, dtype=torch.double)[:2]
    x = e.expand(1, n, 4, 6).clone()
    y = f.expand_as(x).clone()
    # In the first two coordinates: S; alternating S and S^T; S and
    # inverse-transpose S; and alternating S with its own inverse.
    x[:, 1::2, 1] = f
    x[:, 1::2, 2] = -f
    y[:, 1::2, 1:3] = e
    x[:, 1::2, 3] = -e
    actual, shuffled = products.prefix_order_test(x, y, [n], repeats=5, seed=5)[n]
    expected = x.new_tensor([[math.asinh(n / 2) / n, math.asinh(.5), math.asinh(.5) / n, 0]])
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    # Reorderings affect the two noncommuting pairs only.
    for i in (0, 3):
        torch.testing.assert_close(shuffled[..., i], actual[..., i].expand(5, -1), atol=1e-12, rtol=0)
    assert (shuffled[..., 1] < actual[..., 1]).all()
    assert (shuffled[..., 2] > actual[..., 2]).all()


def test_stable_product_beyond_fp64_range_and_singular_steps():
    x = torch.zeros(1, 1024, 4, 6, dtype=torch.double)
    x[..., 0] = 1
    y = x.clone()
    y[:, :, 0] *= 3
    y[:, :, 1] *= -1  # singular every step, but product has norm one
    y[:, :, 2] *= -5  # det < 0
    y[:, :, 3] *= 0
    actual, shuffled = products.prefix_order_test(x, y, [1024], repeats=3, seed=7)[1024]
    expected = x.new_tensor([[math.log(4), 0., math.log(4), 0.]])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(shuffled, expected.expand_as(shuffled))


def test_invalid_inputs_and_degenerate_products_fail_explicitly():
    x = torch.eye(6).view(1, 6, 1, 6)
    kwargs = dict(repeats=3, seed=9)
    with pytest.raises(FloatingPointError):
        products.prefix_order_test(x, -x, [6], **kwargs)
    with pytest.raises(FloatingPointError):
        products.prefix_order_test(x, x * float("nan"), [2], **kwargs)
    with pytest.raises(ValueError):
        products.prefix_order_test(x, x[:, 1:], [2], **kwargs)
    for lengths in ([], [0], [7], [3, 3], [1.0]):
        with pytest.raises(ValueError):
            products.prefix_order_test(x, x, lengths, **kwargs)
    with pytest.raises(ValueError):
        products.prefix_order_test(x, x, [1], repeats=0, seed=3)
    with pytest.raises(ValueError):
        products.prefix_map_order_test(x, [2], **kwargs)
    with pytest.raises(FloatingPointError):
        products.prefix_map_order_test(torch.full((1, 2, 1, 6, 6), torch.inf), [2], **kwargs)
