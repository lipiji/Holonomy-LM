"""CPU references for paired common-frame statistics and block aggregation."""

import json

import pytest
import torch
import torch.nn.functional as F

from holonomy_lm.offline.analysis import measure_scan, summarize
from holonomy_lm.offline.geometry import common_frame_terms, observed_maps
from holonomy_lm.triton_gauge_kernel import flash_closed_loop_spin4_scan


def _scan():
    rng = torch.Generator().manual_seed(237)

    def rand(*suffix):
        return torch.randn(2, 7, 3, *suffix, generator=rng)

    gamma = rand() * 0.6
    gamma[:, :, 1] = 0
    gamma[:, :, 2] = torch.tensor([0, -0.125, 0.25, 0, 0, 0.125, 0])
    args = rand(6) * 0.2, F.normalize(rand(4), dim=-1), F.normalize(rand(4), dim=-1), gamma
    trace = flash_closed_loop_spin4_scan(*args, force_pytorch=True)
    return dict(zip("gen u_hat p_hat gamma_fb qL qR CL CR".split(), (*args, *trace)))


def _explicit(terms):
    eye = torch.eye(6, dtype=torch.double)
    product = eye
    for m in terms:
        product = (eye + m) @ product
    rate = torch.linalg.svdvals(product)[0].log().item() / len(terms)
    scores = []
    for a, b in zip(terms[:-1], terms[1:]):
        weight = a.norm() * b.norm()
        if weight:
            scores.append((b @ a).trace().item() / weight.item())
    return rate, sum(scores) / len(scores) if scores else None


def test_every_sample_and_block_uses_the_same_permutations_for_both_statistics():
    scan = _scan()
    x, y = common_frame_terms(**scan)
    maps = observed_maps(**scan)
    rows = measure_scan(scan, [1, 5, 7], repeats=5, seed=71, gamma_eps=0.125)
    assert len(rows) == 2 * 3 * 3
    for row in rows:
        b, n, t = row["sample"], row["block"], row["length"]
        terms = x[b, :t, n, :, None] * y[b, :t, n, None, :]
        rate, cross = _explicit(terms)
        assert row["ftle"] == pytest.approx(rate, abs=1e-12)
        assert row["cross_mean"] == pytest.approx(cross, abs=1e-12)
        assert row["frame_abs_error"] < 1e-12
        if t > 1:
            transmission = torch.linalg.matrix_norm(terms[1:] @ terms[:-1]).mean().item()
            assert row["cross_product_norm_mean"] == pytest.approx(transmission, abs=1e-12)
        rng = torch.Generator().manual_seed(71)
        for draw in range(5):
            order = torch.randperm(t, generator=rng)
            shuffled = terms[order]
            dense = torch.eye(6, dtype=torch.double)
            for index in order:
                dense = maps[b, index, n] @ dense
            direct_rate = torch.linalg.matrix_norm(dense, ord=2).log().item() / t
            assert row["direct_shuffled_ftle"][draw] == pytest.approx(direct_rate, abs=1e-12)
            rate, cross = _explicit(shuffled)
            assert row["shuffled_ftle"][draw] == pytest.approx(rate, abs=1e-12)
            assert row["shuffled_cross"][draw] == pytest.approx(cross, abs=1e-12)
        if t == 1:
            assert row["u_pairs"] == row["cross_pairs"] == 0
            assert row["u_mean"] is row["cross_mean"] is row["cross_raw_mean"] is None
        if t == 7:
            assert row["reference_abs_error"] < 1e-12
    json.dumps(rows, allow_nan=False)


def test_gamma_sparsity_and_undefined_cross_pairs():
    rows = measure_scan(_scan(), [7], repeats=5, seed=19, gamma_eps=0.125)
    zero, sparse = rows[1:3]
    assert zero["block"] == 1 and sparse["block"] == 2
    assert zero["gamma_zero_fraction"] == zero["gamma_small_fraction"] == 1
    assert zero["gamma_effective_fraction"] == 0
    assert zero["rho"] is zero["cross_weighted"] is zero["delta_cross"] is None
    assert zero["shuffled_cross"] == [None] * 5
    assert zero["shuffle_cross_count"] == 0 and zero["cross_paired"] is None
    assert zero["cross_raw_mean"] == 0 and zero["cross_pairs"] == 0
    assert sparse["gamma_zero_fraction"] == pytest.approx(4 / 7)
    assert sparse["gamma_small_fraction"] == pytest.approx(6 / 7)
    assert sparse["gamma_effective_fraction"] == pytest.approx(4**2 / (7 * 6))
    assert sparse["cross_pairs"] == 1
    assert sparse["cross_weighted"] == pytest.approx(sparse["cross_mean"])
    assert sparse["shuffle_cross_count"] == sum(x is not None for x in sparse["shuffled_cross"])


def test_sparse_cross_means_only_compare_paired_trajectories():
    scan = _scan()
    scan["gamma_fb"][0, :, 2] = torch.tensor([0, 1, 0, 1, 0, 1, 0])
    rows = measure_scan(scan, [7], repeats=12, seed=32, gamma_eps=0)
    left, right = [r for r in rows if r["block"] == 2]
    assert left["cross_mean"] is left["shuffle_cross_paired"] is None
    assert left["shuffle_cross_mean"] is not None
    stats = summarize([dict(r, layer=7) for r in (left, right)])[0]["stats"]
    assert stats["shuffle_cross_mean"]["n"] == 2
    assert stats["shuffle_cross_paired"]["n"] == stats["cross_paired"]["n"] == 1
    assert stats["delta_cross"]["mean"] == pytest.approx(right["delta_cross"])


def test_shared_draw_means_and_matched_peak_across_ranks():
    def row(rank, block, rate, controls, cross):
        return dict(rank=rank, layer=7, micro=0, sample=0, block=block, length=7, ftle=rate,
                    shuffled_ftle=controls, direct_shuffled_ftle=controls[::-1],
                    shuffled_cross=[None] * 3, cross_mean=cross)

    result = summarize([row(0, 2, 1, [3, 1, 0], None), row(1, 2, 3, [1, 2, 1], -0.5),
                        row(0, 3, 5, [5, 5, 5], 1.0)])
    first, second = result
    assert first["samples"] == 2 and first["stats"]["cross_mean"]["n"] == 1
    assert first["shuffle_block_means"] == [2, 1.5, 0.5]
    assert first["direct_shuffle_block_means"] == [0.5, 1.5, 2]
    assert first["upper_tail"] == 2 / 4  # one tie and the observed order
    assert first["peak"]["rank"] == 1 and first["peak"]["cross_mean"] == -0.5
    assert second["samples"] == 1 and second["upper_tail"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu_on_identical_frozen_traces():
    scan = _scan()
    kwargs = dict(lengths=[1, 5, 7], repeats=6, seed=42, gamma_eps=0.01)
    cpu = measure_scan(scan, **kwargs)
    gpu = measure_scan({k: v.cuda() for k, v in scan.items()}, **kwargs)
    for a, b in zip(cpu, gpu, strict=True):
        for name in ("ftle", "shuffled_ftle", "direct_shuffled_ftle", "cross_mean", "delta_cross"):
            assert b[name] == pytest.approx(a[name], abs=1e-10)
