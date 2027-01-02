"""End-to-end CPU checks for the two LR arms, checkpoint isolation and launcher."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import eval_suite
    import run_v7_phase2 as driver
    import train_base
finally:
    sys.path.pop(0)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _data(folder):
    np.arange(100, dtype=np.uint16).tofile(folder / "train.bin")
    (folder / "meta.json").write_text(json.dumps(dict(tokenizer="test", vocab_size=128, train_tokens=100)))


def _train(monkeypatch, data, dest, *extra):
    args = ["train_base.py", "--arch", "v7_closed_c", "--preset", "nano", "--device", "cpu",
            "--steps", "4", "--seq-len", "8", "--batch-size", "1", "--grad-accum", "2",
            "--lr", "6e-4", "--diag-v7-every", "3", "--v7-save-steps", "2", "--run-id", "cpu",
            "--data-dir", str(data), "--out-dir", str(dest), "--v7-lr-scope", "feedback", *extra]
    monkeypatch.setattr(sys, "argv", args)
    train_base.main()


def test_continuation_is_exact_and_reports_preupdate_projection(tmp_path, monkeypatch):
    _data(tmp_path)
    full, staged = tmp_path / "full", tmp_path / "staged"
    _train(monkeypatch, tmp_path, full)
    _train(monkeypatch, tmp_path, staged, "--stop-at-step", "2")
    latest = staged / "base_latest.pt"
    assert driver._status(staged, "cpu", 2, False) == "skip"
    assert driver._status(staged, "cpu", 4, False) == "resume"
    with pytest.raises(ValueError, match="matching"):
        _train(monkeypatch, tmp_path, staged, "--resume", str(latest), "--v7-lr-scope", "gamma")
    with pytest.raises(ValueError, match="matching"):
        _train(monkeypatch, tmp_path, staged, "--resume", str(latest), "--v7-lr-scale", "0.5")
    _train(monkeypatch, tmp_path, staged, "--resume", str(latest))
    a, b = _load(full / "base_latest.pt"), _load(latest)
    assert a["scheduler"] == b["scheduler"]
    assert all(torch.equal(t, b["model"][k]) for k, t in a["model"].items())
    for i, state in a["optimizer"]["state"].items():
        assert all(torch.equal(v, b["optimizer"]["state"][i][k]) for k, v in state.items())
    assert driver._status(staged, "cpu", 4, False) == "skip"
    updates = [json.loads(x) for x in (staged / "updates.jsonl").read_text().splitlines()]
    assert [x["step"] for x in updates] == [1, 2, 3, 4]
    assert updates[0]["group_lrs"]["feedback_decay"] == pytest.approx(6e-5 / 5)
    prior = _load(staged / "checkpoints/step_000002/pre_step.pt")
    old = prior["model"]["layers.2.mixer.cl_gamma_proj.weight"]
    records = [json.loads(x) for x in (staged / "metrics.rank0.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [1, 2, 3, 4]
    assert [block["weight_norm"] for block in records[1]["layers"][0]["blocks"]] == pytest.approx(
        old.norm(dim=-1).tolist())
    assert records[-1]["valid_tokens"] == 64 and records[-1]["reason"] == "complete"
    with pytest.raises(ValueError, match="match"):
        driver._status(staged, "unrelated", 4, False)
    latest.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verified"):
        driver._status(staged, "cpu", 4, False)


def test_no_mask_in_training_or_mismatched_replay(tmp_path, monkeypatch):
    _data(tmp_path)
    with pytest.raises(SystemExit):
        _train(monkeypatch, tmp_path, tmp_path / "bad", "--v7-mask", "3:0")
    assert not (tmp_path / "bad").exists()
    _train(monkeypatch, tmp_path, tmp_path / "arm", "--stop-at-step", "2")
    prior = tmp_path / "arm/checkpoints/step_000002"
    with pytest.raises(ValueError, match="matching"):
        _train(monkeypatch, tmp_path, tmp_path / "replay", "--diag-replay", str(prior),
               "--v7-lr-scope", "gamma")
    with (tmp_path / "arm/updates.jsonl").open("a") as stream:
        stream.write('{"step": 3}\n')
    with pytest.raises(SystemExit):
        _train(monkeypatch, tmp_path, tmp_path / "arm", "--resume", str(tmp_path / "arm/base_latest.pt"))


def test_phase2_export_can_be_evaluated_with_existing_suite(tmp_path, monkeypatch):
    from types import SimpleNamespace
    _data(tmp_path)
    np.arange(32, dtype=np.uint16).tofile(tmp_path / "val.bin")
    (tmp_path / "meta.json").write_text(json.dumps(dict(tokenizer="utf8-bytes", byte_level=True,
                                                       vocab_size=320, train_tokens=100)))
    dest = tmp_path / "arm"
    _train(monkeypatch, tmp_path, dest)
    args = SimpleNamespace(ckpt=str(dest / "base_latest.pt"), bf16=False, data_dir=str(tmp_path),
                           eval_lengths=[8], batch_size=2, eval_batches=2)
    metrics = eval_suite.run_base_eval(args, torch.device("cpu"))
    assert metrics["checkpoint_step"] == 4 and metrics["ood_ppls"][8] > 1
    assert metrics["eval_counts"][8]["batches"] == 2


def test_phase2_update_failure_keeps_local_evidence_and_blocks_retraining(tmp_path, monkeypatch):
    _data(tmp_path)
    original = train_base.build_optimizer

    def poisoned(*args, **kwargs):
        opt = original(*args, **kwargs)

        def corrupt(optimizer, *_):
            with torch.no_grad():
                optimizer.param_groups[2]["params"][0].fill_(float("inf"))
        opt.register_step_post_hook(corrupt)
        return opt

    monkeypatch.setattr(train_base, "build_optimizer", poisoned)
    folder = tmp_path / "failed"
    with pytest.raises(FloatingPointError, match="update"):
        _train(monkeypatch, tmp_path, folder)
    row = json.loads((folder / "metrics.rank0.jsonl").read_text())
    assert row["layer_updates"]["L3"]["delta_norm"] == "inf"
    assert row["valid_steps"] == 0 and row["layers"][0]["blocks"]
    assert driver._status(folder, "cpu", 4, False) == "failed"
    assert json.loads((folder / "failure/manifest.json").read_text())["step"] == 1
    assert not (folder / "base_latest.pt").exists()


def test_phase2_dry_run_isolated_and_matches_archived_protocol(tmp_path, capsys):
    driver.main(["--out-root", str(tmp_path), "--dry-run"])
    cmds = capsys.readouterr().out.splitlines()
    train = [cmd for cmd in cmds if "train_base.py" in cmd]
    assert len(train) == 2 and len(cmds) == 6
    for cmd, scope in zip(train, ("gamma", "feedback")):
        assert f"--v7-lr-scope {scope} --v7-lr-scale 0.1" in cmd
        assert "--arch v7_closed_c " in cmd and "--steps 2200" in cmd
        assert "--v7-save-steps 180 260 340 360 380" in cmd and "--grad-accum 2" in cmd
        assert "--v7-mask" not in cmd and "kappa" not in cmd
    assert sum("--eval-batches 64" in cmd for cmd in cmds) == 2
    assert sum("--eval-batches 128" in cmd for cmd in cmds) == 2
    assert not any(arch in cmd for arch in ("open_a", "framefree_b", "run_v7_abc", "phase1.py") for cmd in cmds)
    assert not list(tmp_path.iterdir())
    driver.main(["--out-root", str(tmp_path), "--dry-run", "--stop-at-step", "400"])
    assert len(capsys.readouterr().out.splitlines()) == 2
    for invalid in (["--arms", "exact"], ["--arms", "gamma", "gamma"], ["--masks", "3:0"]):
        with pytest.raises(SystemExit):
            driver.parse_args(invalid)


def test_replay_jobs_are_separate_and_block_matched(tmp_path):
    source = tmp_path / "step_000380"
    source.mkdir()
    opts = ["--replay", str(source), "--out-root", str(tmp_path)]
    (source / "manifest.json").write_text(json.dumps(
        dict(scope="gamma", scale=.1, world_size=4, mask="clean", step=380)))
    (source / "pre_step.pt").write_bytes(b"state")
    with pytest.raises(ValueError, match="Incomplete"):
        driver._replay_jobs(driver.parse_args(opts))
    for i in range(4):
        (source / f"rank_{i:03d}.pt").write_bytes(bytes([i]))
    root, jobs = driver._replay_jobs(driver.parse_args(opts))
    assert root == tmp_path / "paired/gamma_step_000380"
    assert [p.name for p, _, _ in jobs] == ["clean", "L3_n20", "L3_n21", "L7_n23", "L7_n22"]
    for _, cmd, _ in jobs:
        assert cmd[cmd.index("--diag-replay") + 1] == str(source)
        assert "--resume" not in cmd and "--stop-at-step" not in cmd
    assert len({job[2] for job in jobs}) == 1
    for mask in (["7:24"], ["4:0"], ["3:1,7:2", "7:2,3:1"]):
        with pytest.raises(ValueError):
            driver._replay_jobs(driver.parse_args(opts + ["--masks", *mask]))


def test_launcher_never_retrains_a_finished_arm(tmp_path, monkeypatch):
    args = ["--out-root", str(tmp_path), "--skip-eval"]
    monkeypatch.setattr(driver, "_validate_data", lambda data: None)
    monkeypatch.setattr(driver, "_require_backend", lambda: None)
    monkeypatch.setattr(driver.v7_suite, "job_id", lambda cmd: " ".join(cmd))
    calls = []

    def launch(cmd, **kwargs):
        value = lambda key: cmd[cmd.index(key) + 1]
        scope = value("--v7-lr-scope")
        path = Path(value("--out-dir"))
        path.mkdir(exist_ok=True)
        step = int(value("--stop-at-step"))
        calls.append((scope, step, "--resume" in cmd))
        info = dict(step=step, run_id=value("--run-id"), world_size=4,
                    reason="stop_at_step" if step < 2200 else "complete")
        ckpt = path / "base_latest.pt"
        ckpt.write_bytes(b"checkpoint")
        (path / "phase2_summary.json").write_text(json.dumps(info))
        for rank in range(4):
            with (path / f"metrics.rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(dict(**info, rank=rank, layers=[], ce_loss=4, grad_norm_fp64=1)) + "\n")
        (path / "phase2_progress.json").write_text(json.dumps(dict(info, checkpoint_sha256=driver.v7_suite.file_digest(ckpt))))
        return driver.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(driver.subprocess, "run", launch)
    driver.main(args + ["--arms", "gamma", "--stop-at-step", "400"])
    driver.main(args + ["--stop-at-step", "400"])
    driver.main(args)
    driver.main(args)
    assert calls == [("gamma", 400, False), ("feedback", 400, False),
                     ("gamma", 2200, True), ("feedback", 2200, True)]
    (tmp_path / "gamma/metrics.rank1.jsonl").write_text("")
    with pytest.raises(ValueError, match="rank evidence"):
        driver.main(args)
    assert len(calls) == 4


def test_cuda_probe_has_time_axis(monkeypatch):
    from holonomy_lm import triton_gauge_kernel
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *shape, **kw: empty(*shape))
    monkeypatch.setattr(triton_gauge_kernel, "_can_use_triton", lambda _: True)
    driver._require_backend()
