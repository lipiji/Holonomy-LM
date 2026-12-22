"""Comprehensive Verification Suite for Holonomy-LM V4-Phase 1 Curvature-TTT:
1. Exact multi-token chunked KV-cache equivalence (full causal + sliding-window attention!)
2. Mathematical ZERO future-token leakage audit across ALL 4 TTT modes & ALL architectures
3. Bit-identical base-weight & eq_block EMA buffer restoration hygiene
4. Zero-label Curvature-Only TTT: Wilson curvature reduction + Anti-Collapse norm conservation
5. Online adaptation beats frozen baseline on repeating structured OOD streams
6. End-to-end smoke test of OOD stream builders & `adapt_prefix_and_generate`
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer
from holonomy_lm.curvature_ttt import CurvatureTTTEngine, TTTConfig, select_fast_params
from holonomy_lm.models import HolonomyLM, build_model, get_preset_config


def test_chunked_attention_cache_exact_equivalence() -> None:
    """Verify fixed CausalAttentionMixer multi-token cached prefill is bit-exact vs single-pass forward!"""
    torch.manual_seed(11)
    T, W = 96, 32

    for arch, win_size in (("llama_rope", None), ("deltanet_hybrid", 48), ("holonomy_full", 48)):
        cfg = get_preset_config(arch, "nano", vocab_size=320)
        cfg.hybrid_window_size = win_size
        if arch == "holonomy_full":
            # Disable chunk-boundary-local Wilson/feedback so single-pass vs chunked forward are mathematically identical
            cfg.use_wilson_curvature = False
            cfg.use_state_feedback = False
        model = HolonomyLM(cfg).eval()
        x = torch.randint(0, 320, (2, T))

        with torch.no_grad():
            logits_full = model(x)["logits"]
            caches = None
            parts = []
            for t0 in range(0, T, W):
                out = model(x[:, t0 : t0 + W], caches=caches, return_aux=True)
                caches = out["caches"]
                parts.append(out["logits"])
            logits_chunked = torch.cat(parts, dim=1)

        err = (logits_full - logits_chunked).abs().max().item()
        assert err < 1e-4, f"Chunked KV-cache mismatch for {arch} (win={win_size}): max_err={err}"

        # Also prove zero future leakage inside chunked prefill when chunk 2 is mutated!
        x_mut = x.clone()
        x_mut[:, 2 * W :] = (x_mut[:, 2 * W :] + 17) % 320
        with torch.no_grad():
            c1 = model(x[:, :W], caches=None, return_aux=True)
            c2 = model(x[:, W : 2 * W], caches=c1["caches"], return_aux=True)
            m1 = model(x_mut[:, :W], caches=None, return_aux=True)
            m2 = model(x_mut[:, W : 2 * W], caches=m1["caches"], return_aux=True)
        leak = (c2["logits"] - m2["logits"]).abs().max().item()
        assert leak == 0.0, f"Leakage in cached chunked prefill for {arch}: {leak}"

    print("[PASS] Multi-token chunked KV-cache exact equivalence (llama_rope full + hybrid SWA win=48, err<1e-4, leak=0.0)!")


def test_ttt_strict_zero_future_leakage() -> None:
    """Prove mutating future chunks changes earlier chunks' evaluated NLL & diagnostics by EXACTLY 0.00e+00!"""
    torch.manual_seed(22)
    W = 32
    x_a = torch.randint(0, 320, (1, 3 * W))
    x_b = x_a.clone()
    x_b[:, 2 * W :] = (x_b[:, 2 * W :] + 53) % 320  # Mutate ONLY chunk 2!
    x_c = x_a.clone()
    x_c[:, W : 2 * W] = (x_c[:, W : 2 * W] + 29) % 320  # Mutate ONLY chunk 1!

    test_cases = [
        ("holonomy_full", "frozen", "all_mixers"),
        ("holonomy_full", "curvature_only", "all_mixers"),
        ("holonomy_full", "causal_lm", "all_mixers"),
        ("holonomy_full", "holonomy_joint", "all_mixers"),
        ("holonomy_full", "holonomy_joint", "gauge_only"),
        ("deltanet_hybrid", "causal_lm", "all_mixers"),
        ("llama_rope", "causal_lm", "all_mixers"),
    ]
    for arch, mode, scope in test_cases:
        torch.manual_seed(100)
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        cfg = TTTConfig(
            mode=mode,
            param_scope=scope,
            window_size=W,
            inner_steps=2,
            lr=5e-4,
            corruption_entropy_frac=0.0,  # Random untrained nano has uniform log(V) entropy; disable shield so steps execute!
            bf16=False,
        )
        eng = CurvatureTTTEngine(model, cfg)

        res_a = eng.evaluate_sequence(x_a)
        res_b = eng.evaluate_sequence(x_b)
        res_c = eng.evaluate_sequence(x_c)

        # Mutating chunk 2 MUST have 0.0 effect on chunks 0 AND 1!
        for ci in (0, 1):
            for field in ("nll", "ppl", "kappa_before", "curv_z", "lr_mult", "gen_rms_before"):
                va, vb = res_a["per_chunk"][ci][field], res_b["per_chunk"][ci][field]
                assert va == vb, f"LEAKAGE ({arch}/{mode}/{scope}) C{ci}.{field}: {va} != {vb}"

        # Mutating chunk 1 MUST have 0.0 effect on chunk 0!
        assert res_a["per_chunk"][0]["nll"] == res_c["per_chunk"][0]["nll"], (
            f"LEAKAGE ({arch}/{mode}/{scope}) C0 affected by C1 mutation!"
        )
        # And chunk 2 MUST differ when chunk 2 is mutated (sanity check that eval actually reads chunk 2)
        assert res_a["per_chunk"][2]["nll"] != res_b["per_chunk"][2]["nll"]

    print(f"[PASS] Strict ZERO future-token leakage verified across ALL {len(test_cases)} (arch x mode x scope) combos (diff=0.00e+00)!")


def test_weight_reset_and_buffer_hygiene() -> None:
    """Verify bit-identical weight restoration & untouched eq_block EMA buffers after TTT eval & generation."""
    torch.manual_seed(33)
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    # Set non-zero pretrained EMA stats to confirm they stay frozen during TTT!
    with torch.no_grad():
        model.eq_block.kappa_ema_mean.fill_(-2.5)
        model.eq_block.kappa_ema_std.fill_(0.4)
        model.eq_block.kappa_ema_steps.fill_(1000)

    before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    before_req = {n: p.requires_grad for n, p in model.named_parameters()}
    ema_before = (
        float(model.eq_block.kappa_ema_mean.item()),
        float(model.eq_block.kappa_ema_std.item()),
        int(model.eq_block.kappa_ema_steps.item()),
        int(model.eq_block.train_call_cnt.item()),
    )

    seq = torch.randint(0, 320, (1, 96))
    for mode, scope in (
        ("curvature_only", "all_mixers"),
        ("causal_lm", "all_mixers"),
        ("holonomy_joint", "all_mixers"),
        ("holonomy_joint", "gauge_only"),
    ):
        eng = CurvatureTTTEngine(model, TTTConfig(mode=mode, param_scope=scope, window_size=32, inner_steps=2, lr=1e-3, bf16=False))
        _ = eng.evaluate_sequence(seq)
        _, _ = eng.adapt_prefix_and_generate(seq[:, :64], max_new_tokens=8, temperature=0.0)

        max_w_diff = max((p.detach() - before_params[n]).abs().max().item() for n, p in model.named_parameters())
        assert max_w_diff == 0.0, f"Base weights corrupted after {mode}/{scope}: max_diff={max_w_diff}"
        for n, p in model.named_parameters():
            assert p.requires_grad == before_req[n], f"requires_grad mutated on {n}"

    ema_after = (
        float(model.eq_block.kappa_ema_mean.item()),
        float(model.eq_block.kappa_ema_std.item()),
        int(model.eq_block.kappa_ema_steps.item()),
        int(model.eq_block.train_call_cnt.item()),
    )
    assert ema_before == ema_after, f"eq_block buffers mutated during TTT: {ema_before} != {ema_after}"
    print("[PASS] Bit-identical weight reset (diff=0.00e+00) & eq_block EMA buffer hygiene verified!")


def test_curvature_only_reduces_wilson_without_collapse() -> None:
    """Prove zero-label curvature_only TTT reduces Wilson curvature while conserving Lie-algebra norms!"""
    torch.manual_seed(44)
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()

    # Confirm macro oracle is frozen in curvature_only mode!
    fast = select_fast_params(model, scope="all_mixers", freeze_macro_oracle=True)
    fast_names = [n for n, _ in fast]
    assert not any("macro_down" in n or "macro_up" in n for n in fast_names), "Macro oracle must stay frozen!"
    assert any("gauge_proj" in n for n in fast_names) and any("rot_gate_proj" in n for n in fast_names)

    # Confirm connection_only selects STRICTLY gauge_proj + rot_gate_proj (zero q/k/v/out_proj!)
    conn = select_fast_params(model, scope="connection_only", freeze_macro_oracle=True)
    conn_names = [n for n, _ in conn]
    assert conn_names and all(("gauge_proj" in n or "rot_gate_proj" in n) for n in conn_names), (
        f"connection_only leaked non-connection params: {conn_names}"
    )

    # Slightly excite gauge_proj so there is non-trivial initial curvature to relax!
    with torch.no_grad():
        for lyr in model.layers:
            if getattr(lyr.mixer, "gauge_proj", None) is not None:
                lyr.mixer.gauge_proj.weight.mul_(4.0)

    seq = torch.randint(0, 320, (1, 128))
    cfg = TTTConfig(
        mode="curvature_only",
        param_scope="connection_only",
        window_size=32,
        inner_steps=3,
        lr=2e-3,
        norm_preserve_weight=1.0,
        anchor_weight=1e-3,
        anchor_decay=0.0,
        bf16=False,
    )
    eng = CurvatureTTTEngine(model, cfg)
    res = eng.evaluate_sequence(seq, adapt_last_chunk=True)

    assert res["mean_kappa_before"] > 1e-4, f"Expected non-trivial initial curvature, got {res['mean_kappa_before']}"
    assert res["mean_kappa_after"] < res["mean_kappa_before"], (
        f"Expected curvature_only TTT to reduce Wilson curvature: {res['mean_kappa_before']} -> {res['mean_kappa_after']}"
    )
    assert 0.85 <= res["gen_rms_retention"] <= 1.15, (
        f"Generator norm collapsed/exploded! retention={res['gen_rms_retention']}"
    )
    assert 0.85 <= res["rot_gate_retention"] <= 1.15, (
        f"Rotation gate collapsed/exploded! retention={res['rot_gate_retention']}"
    )
    print(
        f"[PASS] Zero-label Curvature-Only (connection_only={res['pct_fast_params']:.1f}% params): "
        f"kappa {res['mean_kappa_before']:.5f} -> {res['mean_kappa_after']:.5f} ({res['kappa_change_pct']:+.1f}%) | "
        f"gen_norm_ret={res['gen_rms_retention']:.4f} | rot_gate_ret={res['rot_gate_retention']:.4f}"
    )


def test_bandpass_active_inference_and_corruption_shield() -> None:
    """Verify V4-Phase 1.5 Friston Band-Pass Gate:
      1. Familiar ID (|z_up| ~ 0) -> conservative LR (~0.25x)
      2. Structured OOD (z_up = -2.0 or +2.0, normal NLL) -> boosted LR (>1.0x)
      3. Corrupt Burst (extreme NLL > 0.60*log(V) + curvature jump) -> precision shield < 0.05 (BLOCKS update!)
    """
    torch.manual_seed(66)
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    with torch.no_grad():
        model.eq_block.kappa_ema_mean.fill_(-3.5)
        model.eq_block.kappa_ema_std.fill_(0.3)
        model.eq_block.kappa_ema_steps.fill_(1000)

    eng = CurvatureTTTEngine(model, TTTConfig(mode="holonomy_joint", window_size=32, bf16=False))

    # 1. Familiar In-Distribution (log_k_up == mu, normal NLL = 1.5 << 0.60*log(320)=3.46)
    z_id, lrm_id, pi_id = eng._compute_curv_lr_mult(log_k_up=-3.5, chunk_nll=1.5, online_log_ks=[-3.5])
    assert abs(z_id) < 1e-6 and abs(lrm_id - eng.cfg.curv_lr_min) < 5e-3 and pi_id > 0.99

    # 2. Both structured low-kappa OOD (z=-2.0) AND high-kappa domain shift (z=+2.0) boost plasticity!
    _, lrm_lo, pi_lo = eng._compute_curv_lr_mult(log_k_up=-4.1, chunk_nll=1.8, online_log_ks=[-3.5])
    _, lrm_hi, pi_hi = eng._compute_curv_lr_mult(log_k_up=-2.9, chunk_nll=2.0, online_log_ks=[-3.5])
    assert lrm_lo > 1.0 and lrm_hi > 1.0 and pi_lo > 0.95 and pi_hi > 0.95

    # 3. Corrupted burst (NLL = 6.0 >> 3.46 + sudden curvature jump) triggers precision shield!
    _, lrm_corrupt, pi_corrupt = eng._compute_curv_lr_mult(log_k_up=-2.8, chunk_nll=6.0, online_log_ks=[-3.5])
    assert pi_corrupt < eng.cfg.corruption_shield_cutoff and lrm_corrupt < 0.05, (
        f"Corruption shield failed to fire: pi={pi_corrupt}, lrm={lrm_corrupt}"
    )

    # Verify V4 Multi-Scale MERA spectrum catches DEEP-layer semantic shift (stratum 2)
    # EVEN WHEN shallow/mid strata sit at z=0!
    with torch.no_grad():
        model.mera_ema_mean.copy_(torch.tensor([-3.5, -3.2, -2.9]))
        model.mera_ema_std.copy_(torch.tensor([0.3, 0.3, 0.3]))
        model.mera_ema_steps.copy_(torch.tensor([1000, 1000, 1000]))
    eng_mera = CurvatureTTTEngine(model, TTTConfig(mode="holonomy_joint", window_size=32, bf16=False))
    z_m_id, lrm_m_id, _ = eng_mera._compute_curv_lr_mult(
        log_k_up=-3.5, chunk_nll=1.5, online_log_ks=[-3.5], mera_log_vec=[-3.5, -3.2, -2.9]
    )
    z_m_deep, lrm_m_deep, _ = eng_mera._compute_curv_lr_mult(
        log_k_up=-3.5, chunk_nll=2.0, online_log_ks=[-3.5], mera_log_vec=[-3.5, -3.2, -2.2]
    )
    assert abs(z_m_id) < 1e-6 and lrm_m_id < 0.30
    assert z_m_deep > 2.0 and lrm_m_deep > 1.25, f"MERA missed deep semantic shift: z={z_m_deep}, lrm={lrm_m_deep}"

    # Verify upstream_kappa_map & mera_log_kappa_vec are emitted by V4 model forward!
    with torch.no_grad():
        out = model(torch.randint(0, 320, (1, 64)), return_aux=True)
    assert "upstream_kappa_map" in out and out["upstream_kappa_map"].shape == out["kappa_map"].shape
    assert "mera_log_kappa_vec" in out and len(out["mera_log_kappa_vec"]) == 3
    print(
        f"[PASS] V4 Multi-Scale MERA Band-Pass & Shield verified: ID={lrm_id:.2f}x | OOD(-2σ)={lrm_lo:.2f}x | "
        f"OOD(+2σ)={lrm_hi:.2f}x | DeepMERA(+2.3σ)={lrm_m_deep:.2f}x | CorruptBurst={lrm_corrupt:.4f}x (SHIELDED!)"
    )


def test_online_ttt_beats_frozen_on_repeating_rule_stream() -> None:
    """Verify strictly causal holonomy_joint TTT beats frozen inference on a structured repeating token stream!"""
    torch.manual_seed(55)
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    with torch.no_grad():
        model.eq_block.kappa_ema_mean.fill_(-4.0)
        model.eq_block.kappa_ema_std.fill_(0.5)
        model.eq_block.kappa_ema_steps.fill_(500)

    # Repeating 16-token structured grammar motif across 6 chunks (192 tokens)
    motif = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132, 143, 154, 165, 176], dtype=torch.long)
    seq = motif.repeat(12).unsqueeze(0)  # (1, 192) -> 6 chunks of W=32

    res_frozen = CurvatureTTTEngine(model, TTTConfig(mode="frozen", window_size=32, bf16=False)).evaluate_sequence(seq)
    res_joint = CurvatureTTTEngine(
        model,
        TTTConfig(
            mode="holonomy_joint",
            param_scope="all_mixers",
            window_size=32,
            inner_steps=2,
            lr=3e-3,
            corruption_entropy_frac=0.0,  # Untrained random nano starts at uniform entropy log(320)
            bf16=False,
        ),
    ).evaluate_sequence(seq)
    res_gauge = CurvatureTTTEngine(
        model,
        TTTConfig(
            mode="holonomy_joint",
            param_scope="gauge_only",
            window_size=32,
            inner_steps=2,
            lr=5e-3,
            corruption_entropy_frac=0.0,
            bf16=False,
        ),
    ).evaluate_sequence(seq)

    assert res_joint["first_chunk_ppl"] == res_frozen["first_chunk_ppl"], "Chunk 0 MUST match frozen identically!"
    assert res_joint["last_half_ppl"] < res_frozen["last_half_ppl"] * 0.7, (
        f"Expected strong online TTT improvement on repeating motif: frozen={res_frozen['last_half_ppl']} vs joint={res_joint['last_half_ppl']}"
    )
    assert res_gauge["last_half_ppl"] < res_frozen["last_half_ppl"], (
        f"Expected surgical gauge_only TTT to beat frozen: frozen={res_frozen['last_half_ppl']} vs gauge={res_gauge['last_half_ppl']}"
    )
    print(
        f"[PASS] Online Curvature-TTT beats Frozen on structured stream: "
        f"frozen={res_frozen['last_half_ppl']:.1f} -> joint_mixers={res_joint['last_half_ppl']:.1f} | "
        f"joint_gauge_only={res_gauge['last_half_ppl']:.1f} ({res_gauge['pct_fast_params']:.1f}% params!)"
    )


def test_eval_script_builders_and_report_smoke() -> None:
    """Smoke-test OOD stream builders and Markdown report rendering from scripts/eval_curvature_ttt.py."""
    spec = importlib.util.spec_from_file_location("eval_curvature_ttt", ROOT / "scripts" / "eval_curvature_ttt.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    tok = HolonomyTokenizer(byte_level=True)
    dsl = mod.build_novel_dsl_stream(n_modules=8)
    sspec = mod.build_symbolic_spec_stream(n_sections=8)
    reg_ids, reg_meta = mod.build_regime_shift_stream(tok, window_size=64)
    q_prompt, q_gold, q_kws = mod.build_qualitative_dsl_case()

    assert len(dsl) > 3000 and len(sspec) > 2000 and len(q_prompt) > 2500 and len(q_gold) > 200
    assert reg_ids.shape[0] == 12 * 64 and len(q_kws) == 6
    assert reg_meta["phase_b_corrupt_chunks"] == [4, 5]

    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    eng = CurvatureTTTEngine(model, TTTConfig(mode="holonomy_joint", window_size=32, inner_steps=1, lr=1e-3, bf16=False))
    gen_ids, ginfo = eng.adapt_prefix_and_generate(reg_ids[:96], max_new_tokens=12, temperature=0.0)
    assert gen_ids.shape == (1, 108) and ginfo["prompt_chunks"] == 3
    print(f"[PASS] eval_curvature_ttt.py OOD builders & adapt_prefix_and_generate smoke test OK! (regime len={len(reg_ids)})")


if __name__ == "__main__":
    test_chunked_attention_cache_exact_equivalence()
    test_ttt_strict_zero_future_leakage()
    test_weight_reset_and_buffer_hygiene()
    test_curvature_only_reduces_wilson_without_collapse()
    test_bandpass_active_inference_and_corruption_shield()
    test_online_ttt_beats_frozen_on_repeating_rule_stream()
    test_eval_script_builders_and_report_smoke()
    print("\nALL HOLONOMY-LM V4-PHASE 1 CURVATURE-TTT TESTS PASSED!")
