"""Real CPU training/restart and small deterministic tests for the V7 experiment driver."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_suite
import train_base
import v7_report
import v7_suite
from data.pretrain_data import LMEvalStats, MemmapLMDataset, verify_disjoint_shards
from holonomy_lm.models import get_preset_config


def mini_data(path):
    path.mkdir(exist_ok=True)
    train = np.arange(1, 30, dtype=np.uint16)
    val = np.arange(100, 124, dtype=np.uint16)
    train[-1] = val[-1] = 258
    train.tofile(path / "train.bin")
    val.tofile(path / "val.bin")
    (path / "meta.json").write_text(json.dumps({
        "tokenizer": "utf8-bytes", "vocab_size": 320, "eos_id": 258, "dtype": "uint16",
        "train_tokens": len(train), "val_tokens": len(val), "byte_level": True, "dataset": "synthetic",
    }))
    return path


def test_eval_keeps_last_full_window_and_weights_short_batch(tmp_path, monkeypatch):
    data = mini_data(tmp_path)
    ds = MemmapLMDataset(data / "val.bin", 8)
    assert len(ds) == 3 and ds[2][0].tolist()[0] == 116
    assert len(MemmapLMDataset(data / "val.bin", 25)) == 0

    class FakeLM:
        cfg = SimpleNamespace(use_wilson_curvature=False, arch="test")
        eq_block = None

        def num_parameters(self):
            return 0

        def __call__(self, x, **kwargs):
            return {"ce_loss": torch.tensor(1. if len(x) == 2 else 4.),
                    "think_stats": dict.fromkeys(["think_depth_mean", "think_depth_high_curv",
                                                   "think_depth_low_curv"], 0.)}

    monkeypatch.setattr(eval_suite, "load_ckpt_model", lambda *_: (FakeLM(), None, {"step": 8}))
    args = SimpleNamespace(ckpt="test", bf16=False, data_dir=str(data), eval_lengths=[8, 25],
                           batch_size=2, eval_batches=128)
    result = eval_suite.run_base_eval(args, torch.device("cpu"))
    assert result["ood_ppls"] == {8: round(math.exp(2.), 3)}
    assert result["eval_counts"][8] == {"batches": 2, "windows": 3, "targets": 21}
    assert result["eval_counts"][25]["batches"] == 0
    with pytest.raises(ValueError, match="Non-finite"):
        LMEvalStats().add(float("nan"), torch.ones(1, 2))
    foreign = {"tokenizer_meta": {"name": "incompatible"}}
    monkeypatch.setattr(eval_suite, "load_ckpt_model", lambda *_: (FakeLM(), None, foreign))
    with pytest.raises(ValueError, match="tokenizer"):
        eval_suite.run_base_eval(args, torch.device("cpu"))


def test_loader_isolation_and_epoch_offset():
    ctx = SimpleNamespace(world_size=1, rank=0, device=torch.device("cpu"))
    def sample(offset, rng_draws):
        loader = train_base.training_loader(range(20), ctx, 4, 27)
        torch.randn(rng_draws)
        batches = train_base.training_batches(loader, offset)
        return [next(batches).tolist() for _ in range(11 - offset)]
    first = sample(0, 5)
    assert first == sample(0, 1001)
    assert first[7:] == sample(7, 37)
    assert first[:5] != first[5:10]


def test_interrupted_job_resumes_optimizer_schedule_and_exact_weights(tmp_path, monkeypatch):
    data = mini_data(tmp_path / "data")
    folder = tmp_path / "run"
    cmd = ["python", str(ROOT / "scripts/train_base.py"), "--arch", "v7_closed_c", "--preset", "nano",
           "--steps", "4", "--eval-every", "2", "--batch-size", "2", "--grad-accum", "1",
           "--seq-len", "8", "--eval-lengths", "8", "--device", "cpu",
           "--data-dir", str(data), "--out-dir", str(folder)]
    uid = v7_suite.job_id(cmd)
    calls = []
    def in_process(command, check):
        calls.append(command)
        monkeypatch.setattr(sys, "argv", command[1:])
        train_base.main()
    monkeypatch.setattr(v7_suite.subprocess, "run", in_process)
    # Simulate an interruption after the first checkpoint is durably published.
    def stop_after_save(_):
        if (folder / "base_results.json").exists():
            raise InterruptedError()
    monkeypatch.setattr(train_base, "barrier", stop_after_save)
    with pytest.raises(InterruptedError):
        v7_suite.run_job(cmd)
    assert v7_suite.training_status(folder, uid, 4) == "resume"
    assert v7_suite.training_status(folder, "different", 4) == "start"
    assert v7_suite.training_status(folder, uid, 5) == "start"
    monkeypatch.setattr(train_base, "barrier", lambda _: None)
    v7_suite.run_job(cmd)
    assert "--resume" in calls[-1]
    assert v7_suite.training_status(folder, uid, 4) == "done"
    v7_suite.run_job(cmd)
    assert len(calls) == 2
    ref = tmp_path / "uninterrupted"
    v7_suite.run_job([*cmd[:-1], str(ref)])
    def weights(path):
        return torch.load(path / "base_latest.pt", weights_only=False, map_location="cpu")["model"]
    a, b = weights(folder), weights(ref)
    assert all(torch.equal(a[k], b[k]) for k in a)
    (folder / "base_latest.pt").write_bytes(b"truncated")
    assert v7_suite.training_status(folder, uid, 4) == "start"


def test_job_keys_cover_seed_arch_steps_data_and_checkpoint(tmp_path):
    mini_data(tmp_path)
    ckpt = tmp_path / "test.pt"
    ckpt.write_bytes(b"A")
    command = ["python", "arena", "--preset", "tiny", "--seed", "42", "--steps", "99",
               "--data-dir", str(tmp_path), "--ckpt", str(ckpt)]
    key = v7_suite.job_id(command)
    for value in ("tiny", "42", "99"):
        other = command.copy()
        other[other.index(value)] += "X"
        assert key != v7_suite.job_id(other)
    ckpt.write_bytes(b"B")
    assert key != v7_suite.job_id(command)
    ckpt.write_bytes(b"A")
    (tmp_path / "val.bin").write_bytes(b"other")
    assert key != v7_suite.job_id(command)


def test_arena_cache_rejects_legacy_partial_and_other_seed(tmp_path, monkeypatch):
    out = tmp_path / "arena.json"
    cmd = ["python", "arena", "--out", str(out), "--seed", "42"]
    out.write_text('{"tasks": {}}')
    launched = []
    def run(args, check):
        launched.append(args)
        Path(args[3]).write_text('{"tasks":{"test":{}}}')
    monkeypatch.setattr(v7_suite.subprocess, "run", run)
    v7_suite.run_job(cmd)
    v7_suite.run_job(cmd)
    v7_suite.run_job([*cmd[:-1], "43"])
    assert len(launched) == 2
    out.write_text("{")
    v7_suite.run_job(cmd)
    assert len(launched) == 3


def test_failed_preparation_preserves_user_data_and_validates_new_cache(tmp_path, monkeypatch):
    original = tmp_path / "cache"
    original.mkdir()
    train = original / "train.bin"
    train.write_bytes(b"valuable")
    monkeypatch.setattr(v7_suite.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(ValueError):
        v7_suite.ensure_shards(original, "synthetic", 53)
    assert train.read_bytes() == b"valuable"
    monkeypatch.setattr(v7_suite.subprocess, "run", lambda args, **kw: mini_data(Path(args[-1])))
    ready = v7_suite.ensure_shards(original, "synthetic", 53)
    assert ready != original and train.read_bytes() == b"valuable"
    assert v7_suite.ensure_shards(original, "synthetic", 53) == ready
    assert verify_disjoint_shards(ready)["train_docs_checked"] == 1
    (ready / "val.bin").write_bytes((ready / "train.bin").read_bytes())
    assert verify_disjoint_shards(ready)["exact_doc_overlap"] == 1


def test_report_distinguishes_missing_zero_and_different_widths(tmp_path):
    row = v7_report.causal_row("A", 8, {"n_samples": 50, "clean_correct_count": 0, "clean_em_pct": 0.})
    assert row[2:4] == ["0/50", "0.00%"] and set(row[4:]) == {"N/A"}
    for preset in ("tiny", "small", "base", "medium"):
        widths = {get_preset_config(arch, preset).d_ff for arch in v7_report.ARCHS}
        assert len(widths) == 1
        assert (get_preset_config("holonomy_v62", preset).d_ff in widths) == (preset in ("small", "base"))
    folder = tmp_path / "base136_full_eval"
    folder.mkdir()
    (folder / "wiki128_A.json").write_text(json.dumps({
        "checkpoint_step": 900, "eval_batch_limit": 128, "ood_ppls": {"4096": 42.5},
        "eval_counts": {"4096": {"batches": 30, "windows": 60, "targets": 245700}},
    }))
    report = "\n".join(v7_report.lm_report(tmp_path, "base", ["A"], backfill=True))
    assert "42.5 | 30 | 128 | 60 | 245700" in report


def test_report_rejects_half_trained_or_mismatched_evaluations(tmp_path):
    directory = tmp_path / "lm_tiny_A"
    directory.mkdir()
    summary = directory / "base_results.json"
    summary.write_text(json.dumps({"completed": False, "steps": 1100, "target_steps": 2200}))
    with pytest.raises(ValueError, match="incomplete"):
        v7_report.lm_report(tmp_path, "tiny", ["A"])
    summary.write_text(json.dumps({"completed": True, "steps": 2200, "target_steps": 2200}))
    (directory / "eval_disjoint_id64.json").write_text(json.dumps({"arch": "A", "checkpoint_step": 1100}))
    with pytest.raises(ValueError, match="mismatched"):
        v7_report.lm_report(tmp_path, "tiny", ["A"])
