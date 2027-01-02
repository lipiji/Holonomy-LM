"""V7 read-port diagnostics, pooled statistics, cache ownership and sampling."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.lie_ops import pool_so4_geometry, so4_geometric_compatibility_stats
from holonomy_lm.models import build_model


@torch.no_grad()
def test_intervention_diagnostics_use_actual_read_port_and_own_state_derivative():
    # A = left multiplication by i. u = i, p = 1. An identity frame gives
    # z = 0, u^T A p = 1, while the original (i, 1) gives z = 1.
    one, i = torch.eye(4)[:2]
    p = one.expand(1, 2, 1, 4)
    u = i.expand_as(p)
    v = u[..., 1:]
    gamma = torch.full((1, 2, 1), 2.0)
    mask = torch.tensor([[True, False]])

    def stats(mode, **kwargs):
        return so4_geometric_compatibility_stats(
            v, torch.zeros_like(v), u, p, u, p, gamma,
            intervention={"mode": mode, "token_mask": mask, **kwargs},
        )

    zero = stats("zero_gamma")
    assert zero["gamma_abs_mean"] == 1 and zero["gamma_abs_max"] == 2
    assert zero["diffeo_exact_frac"] == 0.5 and zero["z_mean"] == 1
    identity = stats("identity_frame")
    assert identity["gamma_abs_mean"] == 2
    assert identity["z_mean"] == identity["z_std"] == 0.5
    assert identity["jacobian_mean"] == 1 and identity["jacobian_std"] == 0
    assert identity["diffeo_exact_frac"] == 0.5
    swap = stats("swap_frame", donor_CL_prev=-u, donor_CR_prev=p)
    assert swap["z_mean"] == 0 and swap["z_std"] == 1
    assert swap["jacobian_mean"] == 1 and swap["diffeo_cons_frac"] == 0.5


@torch.no_grad()
def test_diagnostics_match_model_interventions_and_restore_mode():
    torch.manual_seed(55)
    model = build_model("v7_closed_c", preset="nano", vocab_size=64).train()
    model.layers[0].eval()
    model.layers[2].mixer.cl_gamma_proj.bias.fill_(1.5)
    ids = torch.randint(64, (2, 12))
    rng = torch.random.get_rng_state()
    report = model.diagnose_v7_geometry(ids)
    assert model.training and not model.layers[0].training
    assert torch.equal(rng, torch.random.get_rng_state())
    model.eval()
    assert report == model.diagnose_v7_geometry(ids)
    assert not model.training
    assert report["mean"]["jacobian_std"] > 0
    for mode in ("zero_gamma", "identity_frame"):
        out = model(ids, return_aux=True, cl_intervention={"mode": mode})
        stats = out["v7_geom_stats"]
        assert stats["gamma_abs_mean"] == (0 if mode == "zero_gamma" else 1.5)
        assert stats["jacobian_min"] == stats["jacobian_mean"] == 1
        assert stats["diffeo_exact_lhs_mean"] == stats["jacobian_std"] == 0


@torch.no_grad()
def test_cached_prefill_owns_last_frame_and_skips_diagnostics():
    torch.manual_seed(123)
    model = build_model("v7_closed_c", preset="nano", vocab_size=64).eval()
    model.layers[3].mixer.window_size = 8
    ids = torch.randint(64, (2, 24))
    expected = model(ids)["logits"]
    with patch("holonomy_lm.gauge_layers.so4_geometric_compatibility_stats",
               side_effect=AssertionError("cache-only forward ran diagnostics")):
        for batch in (1, 2):
            out = model(ids[:batch, :-1], use_cache=True)
            assert "cl_prev_frames" not in out and "v7_geom_stats" not in out
            conv, _, left, right = out["caches"][2]
            key, value, _ = out["caches"][3]
            assert key.shape[2] == value.shape[2] == 8
            for state in (conv, left, right, key, value):
                assert state.untyped_storage().nbytes() == state.element_size() * state.numel()
            final = model(ids[:batch, -1:], caches=out["caches"])
            torch.testing.assert_close(final["logits"], expected[:batch, -1:], atol=2e-5, rtol=2e-5)
        model.generate(ids, max_new_tokens=2, temperature=1.0)


@torch.no_grad()
def test_zero_feedback_sampling_reproduces_open_loop():
    torch.manual_seed(123)
    a = build_model("v7_open_a", preset="nano", vocab_size=64).eval()
    c = build_model("v7_closed_c_g0", preset="nano", vocab_size=64).eval()
    c.load_state_dict(a.state_dict(), strict=False)
    prompt = torch.tensor([[5, 6, 7, 8, 9]])
    torch.manual_seed(42)
    baseline = a.generate(prompt, max_new_tokens=4, temperature=1.0)
    torch.manual_seed(42)
    assert torch.equal(baseline, c.generate(prompt, max_new_tokens=4, temperature=1.0))


def test_geometry_pooling_uses_extrema_and_between_layer_variance():
    # One sample in layer one, three in layer two. A zero generator has no
    # meaningful direction for the compatibility ratio.
    p, i = torch.eye(4)[:2]

    def stats(n, scale):
        q = p.expand(1, n, 1, 4)
        u = i.expand_as(q)
        v = scale * u[..., 1:]
        return so4_geometric_compatibility_stats(v, v * 0, u, q, q, q, torch.full(q.shape[:-1], scale))

    pooled = pool_so4_geometry([stats(1, 0.0), stats(3, 2.0)])
    assert pooled["compat_ratio"] == 1.0
    assert pooled["gamma_abs_max"] == 2.0 and pooled["gamma_abs_mean"] == 1.5
    assert pooled["jacobian_min"] == 1.0 and pooled["jacobian_mean"] == 4.0
    assert abs(pooled["jacobian_std"] - 3 ** 0.5) < 1e-5
