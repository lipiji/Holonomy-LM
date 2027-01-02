"""Phase 2C measurements are read-only and do not mix trajectories."""

import math

import pytest
import torch
from torch import nn

from holonomy_lm.lie_ops import v7_stretch_metrics
from holonomy_lm.models import build_model
from holonomy_lm.triton_gauge_kernel import capture_v7_scan
from holonomy_lm.v7_block_stats import V7BlockStats, layer_update_stats


def test_real_scan_matches_unobserved_forward_and_gradients():
    torch.manual_seed(23)
    model = build_model("v7_closed_c", preset="nano", vocab_size=64)
    tokens = torch.randint(64, (2, 8))
    params = list(model.parameters())
    plain = model(tokens, labels=tokens)
    expected = torch.autograd.grad(plain["loss"], params)
    stats = V7BlockStats(model, [3])
    scan = {"layer": 3, "micro": 0}
    with stats.capture(0), capture_v7_scan(scan.__setitem__):
        out = model(tokens, labels=tokens)
    gradients = torch.autograd.grad(out["loss"], params)
    assert torch.equal(plain["logits"], out["logits"])
    assert all(torch.equal(a, b) for a, b in zip(expected, gradients))
    assert not any(x.requires_grad for x in stats.sources[3, 0])
    metrics = v7_stretch_metrics(**scan["forward"])
    rows = stats.blocks(scan, metrics)
    assert [x["n"] for x in rows] == list(range(8))
    assert [x["head"] for x in rows] == [0] * 4 + [1] * 4
    for n, row in enumerate(rows):
        assert row["ftle_max"] == metrics["ftle"][:, n].max().item()
        assert row["A_norm_max"] == metrics["A_norm"][:, :, n].max().item()
        assert row["kappa_max"] == metrics["kappa"][:, :, n].max().item()
        assert row["adjoint_max"] == scan["backward"]["adjoint"][:, :, n].max().item()
        assert row["projection_abs_max"] == 0
        assert row["bias"] == pytest.approx(0.05)
    stats.clear()
    assert not stats.sources


def _toy():
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    mixer = model.layers[0].mixer = nn.Module()
    mixer.n_blocks = 2
    gamma = mixer.cl_gamma_proj = nn.Linear(2, 2)
    with torch.no_grad():
        gamma.weight.copy_(torch.tensor([[3., 4.], [0., 0.]]))
        gamma.bias.copy_(torch.tensor([0.125, -0.5]))
    return model, gamma


def test_gamma_sources_come_from_pre_update_projection_and_same_sample():
    model, gamma = _toy()
    stats = V7BlockStats(model, [1])
    h = torch.tensor([[[0., 0.], [1., 2.]], [[4., 5.], [0., 1.]]])
    with torch.amp.autocast("cpu", dtype=torch.bfloat16), stats.capture(1):
        actual = gamma(h).detach().float()
    # A masked replay gets the applied gamma from the scan itself.
    actual[..., 1] = 0
    with torch.no_grad():
        gamma.weight.zero_()
        gamma.bias.zero_()
    coords = torch.zeros(2, 2, 2, 4)
    coords[0, 1, 0, 1] = 1
    coords[0, 0, 0, 0] = 7
    coords[1, 0, 0, 0] = 23
    adj = torch.zeros_like(actual)
    adj[0, 1, 0] = 10
    scan = {"layer": 1, "micro": 1, "forward": {"gamma_fb": actual},
            "backward": dict(dCL=coords, dCR=-coords, dqL=coords, dqR=coords, dgen=coords, adjoint=adj)}
    metrics = dict.fromkeys(("A_norm", "kappa", "J", "log_sigma_max"), torch.ones_like(actual))
    metrics.update(ftle=torch.tensor([[1., 2.], [4., 5.]]), gap=torch.zeros(2, 2))
    first, second = stats.blocks(scan, metrics)
    assert first["weight_norm"] == 5 and first["bias"] == 0.125
    assert first["ftle_max_sample"] == 1
    x = first["at_adjoint"]
    assert (x["sample"], x["t"], x["ftle"]) == (0, 1, 1)
    assert x["dC"] == 1 and x["dC_max_trajectory"] == 7
    assert x["input_norm"] == pytest.approx(math.sqrt(5))
    assert x["projection"] == 11
    y = first["at_gamma"]
    assert (y["sample"], y["t"], y["ftle"]) == (1, 0, 4)
    assert y["projection"] == 32 and y["gamma"] == actual[1, 0, 0].item()
    assert y["dC_max_trajectory"] == 23
    assert second["bias"] == -0.5 and second["gamma_abs_max"] == 0

    # First offending token in reverse order, not the first location in memory.
    adj[0, 0, 1] = adj[1, 1, 1] = float("nan")
    bad = stats.blocks(scan, metrics)[1]["at_adjoint"]
    assert math.isnan(bad["adjoint"]) and (bad["sample"], bad["t"]) == (1, 1)
    del scan["backward"]
    actual[1, 0, 0] = float("nan")
    first = stats.blocks(scan, metrics)[0]
    assert "at_adjoint" not in first and math.isnan(first["at_gamma"]["gamma"])


def test_capture_removes_hooks_after_failure():
    model, gamma = _toy()
    stats = V7BlockStats(model, [1])
    with pytest.raises(RuntimeError):
        with stats.capture(0):
            raise RuntimeError("simulated failure")
    gamma(torch.zeros(1, 1, 2))
    assert stats.sources == {}


def test_layer_updates_include_real_changes_and_count_tied_weights_once():
    model, gamma = _toy()
    model.shared = nn.Parameter(torch.tensor([3., 4.]))
    model.alias = model.shared
    model.layers[0].other = nn.Parameter(torch.ones(1))
    model.layers.append(nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        model.layers[1].weight.zero_()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.shared.mul_(2)
        gamma.weight[0, 0] += 4
        model.layers[0].other.add_(3)
        model.layers[1].weight.fill_(3)
    stats = layer_update_stats(model, before)
    assert stats["other"] == {"before_norm": 5, "delta_norm": 5, "relative_update": 1}
    assert stats["L1.cl_gamma_proj"]["delta_norm"] == 4
    assert stats["L1"]["delta_norm"] == 5
    assert stats["L1"]["relative_update"] == pytest.approx(5 / math.sqrt(26 + 0.125**2 + 0.5**2))
    assert stats["L2"] == {"before_norm": 0, "delta_norm": 6, "relative_update": None}
