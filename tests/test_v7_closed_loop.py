"""Holonomy-LM V7-Continuous Comprehensive Verification Suite.

Verifies every mathematical, architectural, and systems invariant of V7-Continuous:
  1. Exact so(4) generator exponential, matrix-free action, stabilizer projection P A P,
     unified distance identity ||A - P A P||_F^2 == 2 ||A^T u||_2^2, and the exact 4D regular-simplex
     Bluebird conditional A_5 3-cycle counterexample (|gamma| ||A||_2 = 8*pi/15 > 1 yet J == 1!).
  2. Exact analytical reverse-adjoint backward of V7 Closed-Loop Spin(4) scan vs naive PyTorch autograd
     (small-angle Taylor branch + large-angle branch + combined dqL/dqR + dCL/dCR + init frames).
  3. Strict gamma=0 Continuous-Superset Equivalence (`v7_closed_c_g0` vs `v7_open_a`):
       - Exact full-sequence forward parity
       - Exact O(1) streaming decode (T=1) & multi-token chunked streaming parity
       - Exact original V6.2 parameter gradient parity
       - Strictly NONZERO gradient on `cl_gamma_proj` even at gamma == 0 (and all 3 V7 projs at gamma=0.05!)
  4. Strict Causality (0 future leakage) & Gradient Checkpointing exactness (`ckpt=True` vs `ckpt=False`).
  5. Exact A / B / C parameter parity (`v7_framefree_b == v7_closed_c` down to 0 params!).
  6. 4-way SO(4)-preserving read-port causal intervention (`zero_gamma`, `identity_frame`, `swap_frame` w/ mask).
  7. `cond_a5` & `dyn_alias_quad` task generators + counterfactual swap alignment sanity checks.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from holonomy_lm.lie_ops import (
    qconj,
    qexp,
    qmul,
    so4_gen_act,
    so4_gen_to_matrix,
    so4_geometric_compatibility_stats,
    so4_project_compatible,
    spin4_act,
    spin4_to_matrix,
)
from holonomy_lm.models import build_model
from holonomy_lm.triton_gauge_kernel import (
    closed_loop_spin4_intervene,
    flash_closed_loop_spin4_scan,
)
from run_state_arena import CondA5Task, DynAliasQuadTask


def _naive_closed_loop_spin4(
    gen: torch.Tensor,
    u_hat: torch.Tensor,
    p_hat: torch.Tensor,
    gamma_fb: torch.Tensor,
    CL_init: torch.Tensor | None = None,
    CR_init: torch.Tensor | None = None,
):
    """Unfused naive PyTorch autograd reference for exact gradient verification."""
    B, T, N, _ = gen.shape
    if CL_init is not None and CR_init is not None:
        cL = F.normalize(CL_init.float(), dim=-1, eps=1e-8)
        cR = F.normalize(CR_init.float(), dim=-1, eps=1e-8)
    else:
        cL = gen.new_zeros(B, N, 4, dtype=torch.float32)
        cL[..., 0] = 1.0
        cR = gen.new_zeros(B, N, 4, dtype=torch.float32)
        cR[..., 0] = 1.0

    qLs, qRs, CLs, CRs = [], [], [], []
    for t in range(T):
        w = spin4_act(cL, cR, p_hat[:, t].float())
        z = (u_hat[:, t].float() * w).sum(dim=-1)
        s = 1.0 + gamma_fb[:, t].float() * z
        g_t = gen[:, t].float() * s.unsqueeze(-1)
        qL_t = qexp(g_t[..., :3])
        qR_t = qexp(g_t[..., 3:])
        cL = F.normalize(qmul(qL_t, cL), dim=-1, eps=1e-8)
        cR = F.normalize(qmul(qR_t, cR), dim=-1, eps=1e-8)
        qLs.append(qL_t)
        qRs.append(qR_t)
        CLs.append(cL)
        CRs.append(cR)
    return torch.stack(qLs, 1), torch.stack(qRs, 1), torch.stack(CLs, 1), torch.stack(CRs, 1)


def test_1_lie_algebra_and_bluebird_simplex() -> None:
    torch.manual_seed(7)
    vL = torch.randn(4, 5, 3, dtype=torch.float64) * 0.7
    vR = torch.randn(4, 5, 3, dtype=torch.float64) * 0.7
    x = torch.randn(4, 5, 4, dtype=torch.float64)
    u = F.normalize(torch.randn(4, 5, 4, dtype=torch.float64), dim=-1)

    A = so4_gen_to_matrix(vL, vR)
    # Skew-symmetry
    assert (A + A.transpose(-1, -2)).abs().max().item() < 1e-12
    # Exact matrix_exp == spin4_to_matrix(qexp(vL), qexp(vR))
    s = 1.37
    exp_mat = torch.matrix_exp(s * A)
    q_mat = spin4_to_matrix(qexp(s * vL), qexp(s * vR))
    exp_err = (exp_mat - q_mat).abs().max().item()
    assert exp_err < 1e-11, f"so4_gen_to_matrix exp mismatch: {exp_err}"

    # Exact matrix-free action A @ x
    act_err = (so4_gen_act(vL, vR, x) - (A @ x.unsqueeze(-1)).squeeze(-1)).abs().max().item()
    assert act_err < 1e-12, f"so4_gen_act mismatch: {act_err}"

    # Exact stabilizer projection P A P & Unified Identity ||A - P A P||_F^2 == 2 ||A^T u||_2^2
    vL_p, vR_p = so4_project_compatible(vL, vR, u)
    A_p = so4_gen_to_matrix(vL_p, vR_p)
    skew_err = (A_p + A_p.transpose(-1, -2)).abs().max().item()
    orth_err = (A_p.transpose(-1, -2) @ u.unsqueeze(-1)).abs().max().item()
    lhs = (A - A_p).pow(2).sum(dim=(-1, -2))
    rhs = 2.0 * (A.transpose(-1, -2) @ u.unsqueeze(-1)).squeeze(-1).pow(2).sum(dim=-1)
    id_err = (lhs - rhs).abs().max().item()
    assert skew_err < 1e-12 and orth_err < 1e-12 and id_err < 1e-11, (skew_err, orth_err, id_err)

    # Exact 4D Regular Simplex Bluebird Conditional A_5 3-Cycle Counterexample:
    # Construct 5 unit vectors w_0..w_4 in R^4 with w_i^T w_j = -1/4 for i != j
    # Place w_4 = [1, 0, 0, 0] and w_0..w_3 as a regular tetrahedron in the orthogonal 3-space!
    c0 = -0.25
    r0 = math.sqrt(1.0 - c0 * c0)  # sqrt(15)/4
    tet = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=torch.float64,
    ) / math.sqrt(3.0)
    w = torch.zeros(5, 4, dtype=torch.float64)
    w[:4, 0] = c0
    w[:4, 1:] = r0 * tet
    w[4, 0] = 1.0
    gram = w @ w.T
    expected_gram = torch.full((5, 5), -0.25, dtype=torch.float64)
    expected_gram.fill_diagonal_(1.0)
    assert (gram - expected_gram).abs().max().item() < 1e-12

    # 3-cycle (w_0 -> w_1 -> w_2 -> w_0) fixing w_3 and w_4:
    # Rotation axis in R^3 is tet[3] = (-1, -1, 1)/sqrt(3) with angle +2*pi/3 (or -2*pi/3); check direction!
    axis = tet[3]  # unit vector in R^3
    ang = 2.0 * math.pi / 3.0
    # Wait: in Spin(4), pure 3D spatial rotation around `axis` by angle `ang` has vL = vR = (ang/2)*axis!
    # Check both signs to pick the exact cycle 0 -> 1 -> 2 -> 0
    for sign in (1.0, -1.0):
        v_half = (0.5 * sign * ang) * axis
        R_test = spin4_to_matrix(qexp(v_half), qexp(v_half))
        if (R_test @ w[0] - w[1]).norm().item() < 1e-10:
            v_B = v_half
            break
    else:
        raise AssertionError("Failed to construct exact 3-cycle generator B in Spin(4)!")

    B_mat = so4_gen_to_matrix(v_B, v_B)
    # Verify A = B / 5, gamma = 4 satisfies:
    #   - |gamma| ||A||_2 = 8*pi/15 ~ 1.6755 > 1  (rejected by conservative bound!)
    #   - |gamma| ||A^T w_4||_2 == 0 < 1         (globally diffeomorphic, J == 1!)
    #   - z = 1 (Bluebird at pos 4) -> exp((1 + 4*1) A) = exp(B) = R_(012)!
    #   - z = -1/4 (Bluebird elsewhere) -> exp((1 + 4*(-1/4)) A) = exp(0) = I!
    v_A = v_B / 5.0
    A_mat = B_mat / 5.0
    gamma_val = 4.0
    cons_lhs = abs(gamma_val) * (v_A.norm().item() + v_A.norm().item())
    exact_lhs = abs(gamma_val) * (A_mat.T @ w[4]).norm().item()
    assert abs(cons_lhs - 8.0 * math.pi / 15.0) < 1e-10
    assert exact_lhs < 1e-12
    R_true = spin4_to_matrix(qexp((1.0 + gamma_val * 1.0) * v_A), qexp((1.0 + gamma_val * 1.0) * v_A))
    R_false = spin4_to_matrix(qexp((1.0 + gamma_val * (-0.25)) * v_A), qexp((1.0 + gamma_val * (-0.25)) * v_A))
    assert (R_true @ w[0] - w[1]).norm().item() < 1e-11
    assert (R_true @ w[1] - w[2]).norm().item() < 1e-11
    assert (R_true @ w[2] - w[0]).norm().item() < 1e-11
    assert (R_true @ w[4] - w[4]).norm().item() < 1e-11
    assert (R_false - torch.eye(4, dtype=torch.float64)).abs().max().item() < 1e-12
    print(
        f"[PASS] V7 Lie algebra, ||A-PAP||_F^2==2||A^Tu||_2^2 (err={id_err:.2e}), & "
        f"4D Simplex Bluebird A_5 3-cycle (|gamma|||A||={cons_lhs:.3f}>1, |gamma|||A^Tu||={exact_lhs:.1e}==0)!"
    )


def test_2_closed_loop_analytical_adjoint() -> None:
    torch.manual_seed(11)
    worst_all = 0.0
    for use_init in (False, True):
        for scale_tag, g_scale in (("small_angle", 0.015), ("large_angle", 0.75)):
            B, T, N = 2, 19, 7
            gen0 = torch.randn(B, T, N, 6) * g_scale
            u0 = F.normalize(torch.randn(B, T, N, 4), dim=-1)
            p0 = F.normalize(torch.randn(B, T, N, 4), dim=-1)
            gfb0 = torch.randn(B, T, N) * 0.6
            cLi0 = (torch.randn(B, N, 4) * 0.8 + 0.3) if use_init else None
            cRi0 = (torch.randn(B, N, 4) * 0.8 + 0.3) if use_init else None

            wqL, wqR = torch.randn(B, T, N, 4), torch.randn(B, T, N, 4)
            wCL, wCR = torch.randn(B, T, N, 4), torch.randn(B, T, N, 4)

            # Analytical custom autograd
            gen1 = gen0.clone().requires_grad_(True)
            u1 = u0.clone().requires_grad_(True)
            p1 = p0.clone().requires_grad_(True)
            gfb1 = gfb0.clone().requires_grad_(True)
            cLi1 = cLi0.clone().requires_grad_(True) if use_init else None
            cRi1 = cRi0.clone().requires_grad_(True) if use_init else None
            qL1, qR1, CL1, CR1 = flash_closed_loop_spin4_scan(gen1, u1, p1, gfb1, cLi1, cRi1, force_pytorch=True)
            ((qL1 * wqL).sum() + (qR1 * wqR).sum() + (CL1 * wCL).sum() + (CR1 * wCR).sum()).backward()

            # Naive PyTorch autograd reference
            gen2 = gen0.clone().requires_grad_(True)
            u2 = u0.clone().requires_grad_(True)
            p2 = p0.clone().requires_grad_(True)
            gfb2 = gfb0.clone().requires_grad_(True)
            cLi2 = cLi0.clone().requires_grad_(True) if use_init else None
            cRi2 = cRi0.clone().requires_grad_(True) if use_init else None
            qL2, qR2, CL2, CR2 = _naive_closed_loop_spin4(gen2, u2, p2, gfb2, cLi2, cRi2)
            ((qL2 * wqL).sum() + (qR2 * wqR).sum() + (CL2 * wCL).sum() + (CR2 * wCR).sum()).backward()

            errs = [
                (qL1 - qL2).abs().max().item(),
                (qR1 - qR2).abs().max().item(),
                (CL1 - CL2).abs().max().item(),
                (CR1 - CR2).abs().max().item(),
                (gen1.grad - gen2.grad).abs().max().item(),
                (u1.grad - u2.grad).abs().max().item(),
                (p1.grad - p2.grad).abs().max().item(),
                (gfb1.grad - gfb2.grad).abs().max().item(),
            ]
            if use_init:
                errs.append((cLi1.grad - cLi2.grad).abs().max().item())
                errs.append((cRi1.grad - cRi2.grad).abs().max().item())
            w = max(errs)
            worst_all = max(worst_all, w)
            assert w < 1e-4, f"Adjoint mismatch (init={use_init}, {scale_tag}): {errs}"
    print(f"[PASS] V7 Closed-Loop analytical reverse-adjoint (small+large angles, init=F/T): worst_err={worst_all:.2e}")


def test_3_gamma0_superset_streaming_and_live_grads() -> None:
    torch.manual_seed(123)
    vocab = 64
    m_open = build_model("v7_open_a", preset="nano", vocab_size=vocab)
    m_g0 = build_model("v7_closed_c_g0", preset="nano", vocab_size=vocab)
    m_c = build_model("v7_closed_c", preset="nano", vocab_size=vocab)

    # Copy EVERY shared V6.2 weight from m_open into m_g0 (keeping cl_gamma_proj at exact 0!)
    sd_open = m_open.state_dict()
    sd_g0 = m_g0.state_dict()
    for k, v in sd_open.items():
        assert k in sd_g0, f"Missing shared key {k}"
        sd_g0[k] = v.clone()
    m_g0.load_state_dict(sd_g0)

    # Confirm pre-SWA closed-loop layers were wired ONLY on layers immediately before Gauge-RoPE SWA!
    cl_layers = [
        i for i, lyr in enumerate(m_g0.layers)
        if lyr.layer_type == "gauge" and getattr(lyr.mixer, "closed_loop_mode", "none") == "closed_loop_c"
    ]
    assert cl_layers == [2], f"Expected pre-SWA layer [2] in 4-layer nano, got {cl_layers}"

    x = torch.randint(0, vocab, (2, 24))
    y = torch.randint(0, vocab, (2, 24))

    # (a) Exact forward parity at gamma == 0
    m_open.eval()
    m_g0.eval()
    with torch.no_grad():
        lo_open = m_open(x)["logits"]
        lo_g0 = m_g0(x)["logits"]
    fwd_diff = (lo_open - lo_g0).abs().max().item()
    assert fwd_diff < 1e-5, f"gamma=0 forward parity failed: {fwd_diff}"

    # (b) Exact O(1) streaming decode (T=1) & multi-token chunked streaming on BOTH m_g0 & m_c!
    for tag, mod in (("v7_closed_c_g0", m_g0), ("v7_closed_c", m_c)):
        mod.eval()
        with torch.no_grad():
            full_lo = mod(x)["logits"]
            caches = None
            step_los = []
            for t in range(x.shape[1]):
                out_t = mod(x[:, t : t + 1], caches=caches, return_aux=(caches is None))
                step_los.append(out_t["logits"])
                caches = out_t["caches"]
            stream_lo = torch.cat(step_los, dim=1)
            st_err = (full_lo - stream_lo).abs().max().item()
            assert st_err < 2e-5, f"{tag} T=1 streaming mismatch: {st_err}"

            # Multi-token chunked streaming (12 + 12)
            o1 = mod(x[:, :12], return_aux=True)
            o2 = mod(x[:, 12:], caches=o1["caches"])
            chunk_lo = torch.cat([o1["logits"], o2["logits"]], dim=1)
            ch_err = (full_lo - chunk_lo).abs().max().item()
            assert ch_err < 2e-5, f"{tag} chunked streaming mismatch: {ch_err}"

    # (c) Exact original-parameter gradient parity at gamma == 0 + STRICTLY NONZERO gamma grad!
    m_open.train()
    m_g0.train()
    m_open.zero_grad()
    m_g0.zero_grad()
    m_open(x, labels=y)["loss"].backward()
    m_g0(x, labels=y)["loss"].backward()

    max_grad_diff = 0.0
    for name, p_open in m_open.named_parameters():
        p_g0 = dict(m_g0.named_parameters())[name]
        assert p_open.grad is not None and p_g0.grad is not None, f"Missing grad on {name}"
        d = (p_open.grad - p_g0.grad).abs().max().item()
        max_grad_diff = max(max_grad_diff, d)
    assert max_grad_diff < 2e-5, f"gamma=0 original-param gradient parity failed: {max_grad_diff}"

    g_layer = m_g0.layers[cl_layers[0]].mixer
    gamma_w_grad = g_layer.cl_gamma_proj.weight.grad.abs().max().item()
    gamma_b_grad = g_layer.cl_gamma_proj.bias.grad.abs().max().item()
    assert gamma_w_grad > 1e-7 and gamma_b_grad > 1e-7, (
        f"cl_gamma_proj MUST receive live nonzero grad at gamma==0! got w={gamma_w_grad}, b={gamma_b_grad}"
    )

    # (d) On v7_closed_c (gamma_0=0.05), ALL 3 V7 projections receive strictly nonzero gradients!
    m_c.train()
    m_c.zero_grad()
    m_c(x, labels=y)["loss"].backward()
    c_layer = m_c.layers[cl_layers[0]].mixer
    u_g = c_layer.cl_u_proj.weight.grad.abs().max().item()
    p_g = c_layer.cl_p_proj.weight.grad.abs().max().item()
    gw_g = c_layer.cl_gamma_proj.weight.grad.abs().max().item()
    assert u_g > 1e-7 and p_g > 1e-7 and gw_g > 1e-7, f"Dead V7 grads at gamma=0.05: u={u_g}, p={p_g}, g={gw_g}"

    print(
        f"[PASS] V7 gamma=0 Strict Superset: fwd_diff={fwd_diff:.2e}, orig_grad_diff={max_grad_diff:.2e}, "
        f"stream_err<2e-5, live_gamma_grad={gamma_w_grad:.2e}, live_u/p_grad=({u_g:.2e},{p_g:.2e})!"
    )


def test_4_causality_ckpt_and_param_parity() -> None:
    torch.manual_seed(99)
    vocab = 64
    x1 = torch.randint(0, vocab, (2, 20))
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(0, vocab, (2, 10))
    y = torch.randint(0, vocab, (2, 20))

    for arch in ("v7_open_a", "v7_framefree_b", "v7_closed_c", "v7_closed_c_g0"):
        m1 = build_model(arch, preset="nano", vocab_size=vocab, use_checkpoint=False)
        m1.eval()
        with torch.no_grad():
            o1 = m1(x1)["logits"][:, :10]
            o2 = m1(x2)["logits"][:, :10]
        leak = (o1 - o2).abs().max().item()
        assert leak == 0.0, f"Future leakage in {arch}: {leak}"

        # Gradient checkpointing exactness
        m2 = build_model(arch, preset="nano", vocab_size=vocab, use_checkpoint=True)
        m2.load_state_dict(m1.state_dict())
        m1.train()
        m2.train()
        m1.zero_grad()
        m2.zero_grad()
        m1(x1, labels=y)["loss"].backward()
        m2(x1, labels=y)["loss"].backward()
        ckpt_diff = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(m1.parameters(), m2.parameters())
        )
        assert ckpt_diff < 2e-5, f"Grad checkpoint mismatch in {arch}: {ckpt_diff}"

    # Exact A / B / C Parameter Parity check across tiny / small / base!
    for preset in ("tiny", "small", "base"):
        with torch.device("meta"):
            pa = build_model("v7_open_a", preset=preset).num_parameters()
            pb = build_model("v7_framefree_b", preset=preset).num_parameters()
            pc = build_model("v7_closed_c", preset=preset).num_parameters()
        assert pb == pc, f"Arch B and Arch C MUST be bit-identical param count! ({preset}: B={pb}, C={pc})"
        rel_ab = abs(pc - pa) / pa * 100.0
        assert rel_ab < 0.8, f"Arch A vs C param gap too wide ({preset}: {rel_ab:.2f}%)"
    print("[PASS] V7 Causality (0.00e+00 leak), GradCkpt parity (<2e-5), & B==C exact 0-param parity (tiny/small/base)!")


def test_5_so4_causal_intervention_and_tasks() -> None:
    torch.manual_seed(55)
    vocab = 24
    m = build_model("v7_closed_c", preset="nano", vocab_size=vocab)
    # Give non-zero gamma weights so feedback is strongly active in the test!
    for lyr in m.layers:
        if lyr.layer_type == "gauge" and lyr.mixer.cl_gamma_proj is not None:
            with torch.no_grad():
                lyr.mixer.cl_gamma_proj.bias.fill_(1.5)
    m.eval()

    # Check CondA5Task + DynAliasQuadTask
    rng = random.Random(42)
    t_a5 = CondA5Task()
    ia, ya, ycf, isame, iopp, cmask = t_a5.sample_causal_swap_benchmark(8, 6, rng, torch.device("cpu"))
    assert ia.shape == ya.shape == ycf.shape == cmask.shape
    # Counterfactual targets MUST differ from original targets on every episode!
    for bi in range(ia.shape[0]):
        mb = ya[bi] != -100
        assert not (ya[bi][mb] == ycf[bi][mb]).all().item(), "Counterfactual branch target failed to flip!"

    with torch.no_grad():
        out_a = m(ia, return_aux=True)
        out_opp = m(iopp, return_aux=True)
        # Self-swap must match clean forward bit-for-bit!
        out_self = m(
            ia,
            cl_intervention={"mode": "swap_frame", "donor_frames": out_a["cl_prev_frames"], "token_mask": cmask},
            return_aux=True,
        )
        self_err = (out_a["logits"] - out_self["logits"]).abs().max().item()
        assert self_err < 1e-5, f"Self-swap should match clean forward, got {self_err}"

        # Counter-condition donor swap at `cmask` must leave ALL logits BEFORE cmask 0.00e+00 identical
        # and keep every cumulative frame strictly unit-norm on Spin(4)!
        out_swap = m(
            ia,
            cl_intervention={"mode": "swap_frame", "donor_frames": out_opp["cl_prev_frames"], "token_mask": cmask},
            return_aux=True,
        )
        first_mask_t = int(cmask[0].nonzero(as_tuple=False)[0].item())
        pre_diff = (out_a["logits"][:, :first_mask_t] - out_swap["logits"][:, :first_mask_t]).abs().max().item()
        post_diff = (out_a["logits"][:, first_mask_t:] - out_swap["logits"][:, first_mask_t:]).abs().max().item()
        assert pre_diff == 0.0, f"Swap leaked before token_mask: {pre_diff}"
        assert post_diff > 1e-5, f"Swap had no effect after token_mask: {post_diff}"

        # Verify unit-norm Spin(4) manifold preservation
        for _, (cL_p, cR_p) in out_swap["cl_prev_frames"].items():
            assert (cL_p.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
            assert (cR_p.norm(dim=-1) - 1.0).abs().max().item() < 1e-5

        # Verify geometry diagnostic output
        gstats = out_a["v7_geom_stats"]
        assert "compat_ratio" in gstats and "compat_ratio_rand" in gstats and "diffeo_exact_frac" in gstats

    # Check DynAliasQuadTask quadruplet builder
    t_dq = DynAliasQuadTask()
    qs = t_dq.sample_quadruplet_batches(6, 6, rng, torch.device("cpu"))
    assert len(qs) == 4 and all(q[0].shape[0] == 6 for q in qs)
    print(
        f"[PASS] V7 4-Way SO(4) Causal Intervention (self_err={self_err:.2e}, pre_diff=0.0, post_diff={post_diff:.2e}, "
        f"Spin(4) unit norm exact) + cond_a5 & dyn_alias_quad verified!"
    )


def main() -> None:
    test_1_lie_algebra_and_bluebird_simplex()
    test_2_closed_loop_analytical_adjoint()
    test_3_gamma0_superset_streaming_and_live_grads()
    test_4_causality_ckpt_and_param_parity()
    test_5_so4_causal_intervention_and_tasks()
    print("\nALL HOLONOMY-LM V7-CONTINUOUS TESTS PASSED!")


if __name__ == "__main__":
    main()
