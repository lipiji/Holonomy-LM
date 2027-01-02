"""Paired, per-trajectory statistics for one observed V7 scan."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch

from ..lie_ops import v7_stretch_metrics
from .geometry import adjacent_cosine, common_frame_terms, cross_terms, observed_maps
from .products import permutation_indices, prefix_map_order_test, prefix_order_test


def _ratio(num, den):
    return num / den.masked_fill(den == 0, float("nan"))


def _shuffled_cross(x, y, repeats, seed):
    """Mean normalized cross term on exactly the same permutations as the FTLE test."""
    B, T, N, _ = x.shape
    orders = permutation_indices(T, repeats, seed).to(x.device)
    rows = []
    for batch in orders.split(max(1, 262144 // (B * T * N))):
        def reorder(v):
            return v.index_select(1, batch.flatten()).reshape(B * len(batch), T, N, 6)

        score, valid, _ = cross_terms(reorder(x), reorder(y))
        avg = _ratio(score.sum(dim=1), valid.sum(dim=1).double())
        rows.append(avg.view(B, len(batch), N).transpose(0, 1))
    return torch.cat(rows)


def _optional(x):
    if math.isnan(x):
        return None
    if not math.isfinite(x):
        raise FloatingPointError("Nonfinite trajectory statistic")
    return x


@torch.no_grad()
def measure_scan(data, lengths, *, repeats, seed, gamma_eps):
    """One row per sample, block and prefix. No peak selection or cross-sample pooling."""
    if gamma_eps < 0 or not math.isfinite(gamma_eps):
        raise ValueError("Expected a finite nonnegative gamma threshold")
    if not torch.stack([torch.isfinite(t).all() for t in data.values()]).all().item():
        raise FloatingPointError("Nonfinite forward scan")
    gamma = data["gamma_fb"].double().abs()
    B, T, N = gamma.shape
    lengths = tuple(lengths)
    if T not in lengths:
        raise ValueError("Include the complete scan to verify the common-frame product")
    x, y = common_frame_terms(**data)
    rates = prefix_order_test(x, y, lengths, repeats=repeats, seed=seed)
    direct = prefix_map_order_test(observed_maps(**data), lengths, repeats=repeats, seed=seed)
    # Independent time-ordered Ad_R reference, using the same observed Cprev.
    reference = v7_stretch_metrics(**data)
    residual = (reference["ftle"] - rates[T][0]).abs()
    if not torch.allclose(reference["ftle"], rates[T][0], atol=1e-8, rtol=1e-6):
        raise ArithmeticError(f"Ordered FTLE failed reference check; max error {residual.max().item()}")
    frame_errors = torch.stack([(rates[n][0] - direct[n][0]).abs() for n in lengths])
    if not torch.allclose(torch.stack([rates[n][0] for n in lengths]),
                          torch.stack([direct[n][0] for n in lengths]), atol=1e-8, rtol=1e-6):
        raise ArithmeticError(f"Ordered FTLE changed under frame transport; max error {frame_errors.max().item()}")
    cos = {name: adjacent_cosine(data[key]) for name, key in
           (("u", "u_hat"), ("p", "p_hat"), ("gen", "gen"))}
    score, valid, raw = cross_terms(x, y)
    # M_{t+1} M_t = x_{t+1} (y_{t+1}^T x_t) y_t^T. Its norm
    # measures one-way transmission even when the reciprocal trace vanishes.
    forward = (y[:, 1:] * x[:, :-1]).sum(-1)
    product_norm = x[:, 1:].norm(dim=-1) * forward.abs() * y[:, :-1].norm(dim=-1)
    kappa = reference["kappa"]
    pair_weight = kappa[:, 1:] * kappa[:, :-1]
    rows = []
    for i, (length, (actual, shuffled)) in enumerate(rates.items()):
        direct_shuffled = direct[length][1]
        g = gamma[:, :length]
        power = g.square().mean(1)
        mean_log = reference["log_sigma_max"][:, :length].mean(1)
        vals = dict(
            ftle=actual, log_gain=length * actual, mean_log_sigma=mean_log,
            rho=_ratio(actual, mean_log), gap=mean_log - actual,
            gamma_mean_abs=g.mean(1), gamma_max_abs=g.amax(1),
            gamma_zero_fraction=(g == 0).double().mean(1),
            gamma_small_fraction=(g <= gamma_eps).double().mean(1),
            gamma_effective_fraction=torch.where(power > 0, g.mean(1).square() / power, 0),
            kappa_mean=kappa[:, :length].mean(1),
            kappa_max=kappa[:, :length].amax(1),
            J_min=reference["J"][:, :length].amin(1),
            shuffle_ftle_mean=shuffled.mean(0),
            delta_ftle=actual - shuffled.mean(0),
            delta_log_gain=length * (actual - shuffled.mean(0)),
            direct_shuffle_ftle_mean=direct_shuffled.mean(0),
            direct_delta_ftle=actual - direct_shuffled.mean(0),
            frame_abs_error=frame_errors[i],
        )
        if length == T:
            vals["reference_abs_error"] = residual
        pairs = slice(0, length - 1)
        for key, (value, available) in {**cos, "cross": (score, valid)}.items():
            count = available[:, pairs].sum(1).double()
            vals[key + "_pairs"] = count
            vals[key + "_mean"] = _ratio(value[:, pairs].sum(1), count)
        vals["cross_positive_fraction"] = _ratio((score[:, pairs] > 0).sum(1), vals["cross_pairs"])
        vals["cross_abs_mean"] = _ratio(score[:, pairs].abs().sum(1), vals["cross_pairs"])
        vals["cross_raw_mean"] = raw[:, pairs].mean(1)
        vals["cross_weighted"] = _ratio(raw[:, pairs].sum(1), pair_weight[:, pairs].sum(1))
        vals["cross_forward_mean"] = forward[:, pairs].mean(1)
        vals["cross_product_norm_mean"] = product_norm[:, pairs].mean(1)
        controls = _shuffled_cross(x[:, :length], y[:, :length], repeats, seed)
        vals["shuffle_cross_count"] = controls.isfinite().sum(0).double()
        vals["shuffle_cross_mean"] = controls.nanmean(0)
        vals["delta_cross"] = vals["cross_mean"] - vals["shuffle_cross_mean"]
        missing = ~vals["delta_cross"].isfinite()
        for name in ("cross", "shuffle_cross"):
            vals[name + "_paired"] = vals[name + "_mean"].masked_fill(missing, float("nan"))
        # Transfer an entire scan together. Keep draw indices for paired comparisons.
        table = torch.cat((torch.stack(list(vals.values()), dim=2),
                           direct_shuffled.permute(1, 2, 0), shuffled.permute(1, 2, 0),
                           controls.permute(1, 2, 0)), dim=2).tolist()
        for b, samples in enumerate(table):
            for n, entries in enumerate(samples):
                row = {key: _optional(value) for key, value in zip(vals, entries)}
                for key in ("u_pairs", "p_pairs", "gen_pairs", "cross_pairs", "shuffle_cross_count"):
                    row[key] = int(row[key])
                row.update(sample=b, block=n, length=length,
                           direct_shuffled_ftle=entries[-3*repeats:-2*repeats],
                           shuffled_ftle=entries[-2*repeats:-repeats],
                           shuffled_cross=[_optional(v) for v in entries[-repeats:]])
                rows.append(row)
    return rows


def _summary(values):
    present = [x for x in values if x is not None]
    if not present:
        return dict(n=0, mean=None, median=None, p95=None, max=None)
    median, p95 = np.quantile(present, [0.5, 0.95]).tolist()
    return dict(n=len(present), mean=math.fsum(present) / len(present), median=median,
                p95=p95, max=max(present))


def summarize(rows):
    """Compare the observed block mean to the means under shared time permutations."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["layer"], row["block"], row["length"]].append(row)
    out = []
    draws = {"shuffled_ftle", "direct_shuffled_ftle", "shuffled_cross"}
    coordinates = {"layer", "block", "length", "sample", "rank", "micro"} | draws
    for (layer, block, length), group in sorted(grouped.items()):
        stats = {k: _summary([r[k] for r in group]) for k in group[0] if k not in coordinates}
        ordered = stats["ftle"]["mean"]
        # Each draw is one permutation, not B*N independent randomizations.
        peak = max(group, key=lambda r: r["ftle"])
        block_result = dict(layer=layer, block=block, length=length, samples=len(group), stats=stats,
                            peak={k: v for k, v in peak.items() if k not in draws})
        for prefix in ("", "direct_"):
            null = np.mean([r[prefix + "shuffled_ftle"] for r in group], axis=0)
            high = int(np.count_nonzero(null >= ordered - 1e-12 * max(1, abs(ordered))))
            block_result[prefix + "shuffle_block_means"] = null.tolist()
            block_result[prefix + "shuffle_block_p95"] = float(np.quantile(null, 0.95))
            block_result[prefix + "upper_tail"] = (1 + high) / (1 + len(null))
        out.append(block_result)
    return out
