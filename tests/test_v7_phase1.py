"""CPU Phase 1 integration tests, including a real two-rank Gloo failure."""

import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_v7_phase1
import train_base


def _data(folder):
    np.arange(64, dtype=np.uint16).tofile(folder / "train.bin")
    (folder / "meta.json").write_text(json.dumps(dict(tokenizer="test", vocab_size=128, train_tokens=64)))


def _args(folder, name, diagnostic=True):
    cmd = ["train_base.py", "--arch", "v7_closed_c", "--preset", "nano", "--seq-len", "8", "--steps", "2200",
           "--stop-at-step", "2", "--batch-size", "1", "--grad-accum", "2", "--lr", "6e-4",
           "--device", "cpu", "--data-dir", str(folder), "--out-dir", str(folder / name)]
    return cmd + (["--diag-v7-every", "20"] if diagnostic else [])


def _records(path, rank=0):
    return [json.loads(line) for line in (path / f"metrics.rank{rank}.jsonl").read_text().splitlines()]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def test_diagnostic_cutoff_preserves_exact_updates_and_schedule(tmp_path, monkeypatch):
    _data(tmp_path)
    built = []
    original = train_base.build_model

    def keep_model(**kw):
        built.append(original(**kw))
        return built[-1]

    monkeypatch.setattr(train_base, "build_model", keep_model)
    for diagnostic, name in [(False, "plain"), (True, "diag")]:
        monkeypatch.setattr(sys, "argv", _args(tmp_path, name, diagnostic))
        train_base.main()
    assert all(torch.equal(a, b) for a, b in zip(built[0].parameters(), built[1].parameters()))
    path = tmp_path / "diag"
    assert not (path / "base_results.json").exists()
    records = _records(path)
    assert [r["lr"] for r in records] == pytest.approx([6e-4 / 110, 2 * 6e-4 / 110])
    last = records[-1]
    assert last["reason"] == "stop_at_step" and last["valid_tokens"] == 32
    assert last["grad_norm_fp32"] == pytest.approx(last["grad_norm_fp64"], rel=1e-4)
    assert last["valid_tok_s"] > 0
    assert [row["micro"] for row in last["layers"]] == [0, 1]
    for layer in last["layers"]:
        assert layer["layer"] == 3 and layer["ftle"]["nonfinite"] == 0
        assert layer["max_abs"]["adjoint"] > 0 and layer["max_abs"]["dgen"] > 0
        assert layer["gap"]["min"] > -1e-10
        assert layer["ftle"]["min"] <= layer["at_adjoint"]["ftle"] <= layer["ftle"]["max"]


def test_clip_overflow_and_saved_batch_replay(tmp_path, monkeypatch):
    _data(tmp_path)
    builder = train_base.build_model
    models = []

    def build(**kw):
        model = builder(**kw)
        models.append(model)
        if len(models) == 1:
            # Two micros per update. Make the second update finite but too
            # large for the float32 norm reduction.
            count = 0

            def large_grad(grad):
                nonlocal count
                count += 1
                return torch.full_like(grad, 1.57e22) if count == 4 else grad

            next(model.parameters()).register_hook(large_grad)
        return model

    monkeypatch.setattr(train_base, "build_model", build)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "overflow"))
    with pytest.raises(FloatingPointError, match="clip"):
        train_base.main()
    path = tmp_path / "overflow"
    fail = path / "failure"
    record = _records(path)[-1]
    assert record["stage"] == "clip" and record["grad_norm_fp32"] == "inf"
    assert record["grad_norm_fp64"] > 1e22 and record["max_abs_after_clip"] == 0
    assert record["valid_steps"] == 1 and record["valid_tokens"] == 16
    state = _load(fail / "pre_step.pt")
    assert state["step"] == 1 and state["optimizer"]["state"] and state["scheduler"]["last_epoch"] == 1
    assert all(torch.equal(t, state["model"][k]) for k, t in models[0].state_dict().items())
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "plain", False))
    train_base.main()
    # Destroy the original training signal. Replay must use the stored micros.
    np.zeros(64, dtype=np.uint16).tofile(tmp_path / "train.bin")
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "replay") + ["--diag-replay", str(fail)])
    train_base.main()
    replay, = _records(tmp_path / "replay")
    assert replay["step"] == 2 and replay["reason"] == "replayed"
    assert all(torch.equal(a, b) for a, b in zip(models[1].parameters(), models[2].parameters()))


def _ddp_worker(rank, port, root):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), USE_LIBUV="0")
    torch.set_num_threads(1)
    original = train_base.build_optimizer

    def poisoned(*args, **kwargs):
        opt = original(*args, **kwargs)

        def bad_moment(optimizer, *_):
            if rank == 1:
                next(iter(optimizer.state.values()))["exp_avg"].fill_(float("nan"))

        opt.register_step_post_hook(bad_moment)
        return opt

    train_base.build_optimizer = poisoned
    sys.argv = _args(root, "ddp")
    with pytest.raises(FloatingPointError, match="update"):
        train_base.main()
    assert not dist.is_initialized()


@pytest.mark.parametrize("stage", ["forward", "backward", "update"])
def test_first_nonfinite_stage_records_even_between_reports(tmp_path, monkeypatch, stage):
    _data(tmp_path)
    builder = train_base.build_model
    optimizer = train_base.build_optimizer

    def build(**kw):
        model = builder(**kw)
        if stage == "forward":
            def corrupt_loss(_model, inputs, out):
                out["loss"] = out["loss"] * float("nan")
            model.register_forward_hook(corrupt_loss)
        if stage == "backward":
            next(model.parameters()).register_hook(lambda g: torch.full_like(g, float("inf")))
        return model

    def build_optimizer(*args, **kwargs):
        opt = optimizer(*args, **kwargs)
        if stage == "update":
            def corrupt_param(optimizer, *_):
                with torch.no_grad():
                    optimizer.param_groups[0]["params"][0].fill_(float("inf"))
            opt.register_step_post_hook(corrupt_param)
        return opt

    monkeypatch.setattr(train_base, "build_model", build)
    monkeypatch.setattr(train_base, "build_optimizer", build_optimizer)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "bad"))
    with pytest.raises(FloatingPointError, match=stage):
        train_base.main()
    record, = _records(tmp_path / "bad")
    assert record["stage"] == stage and record["local_nonfinite"]
    assert record["valid_steps"] == 0 and record["reason"] == "nonfinite"
    assert record["micros"][0]["ce_loss"] > 0
    assert record["micro"] == (1 if stage == "update" else 0)
    assert bool(record["layers"][0]["max_abs"]) == (stage != "forward")
    state = _load(tmp_path / "bad/failure/pre_step.pt")
    assert all(torch.isfinite(t).all() for t in state["model"].values())


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_single_rank_adam_failure_stops_all_ranks_and_preserves_prior_state(tmp_path):
    _data(tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_ddp_worker, args=(port, tmp_path), nprocs=2)
    path = tmp_path / "ddp"
    fail = path / "failure"
    state = _load(fail / "pre_step.pt")
    assert state["step"] == 0 and state["world_size"] == 2 and not state["optimizer"]["state"]
    batches = []
    for rank in range(2):
        record, = _records(path, rank)
        assert record["stage"] == "update" and record["valid_tokens"] == 0
        assert bool(record["local_nonfinite"]) == bool(rank)
        if rank:
            assert next(iter(record["local_nonfinite"])).endswith(".exp_avg")
        evidence = _load(fail / f"rank_{rank:03d}.pt")
        assert "rng" in evidence and len(evidence["batches"]) == 2
        batches.append(evidence["batches"][0][0])
    assert not torch.equal(*batches)


def test_phase1_launch_is_closed_c_only_and_protects_evidence(tmp_path, capsys):
    run_v7_phase1.main(["--dry-run"])
    printed = capsys.readouterr().out
    assert "tests/test_triton_kernel.py --v7-long-only" in printed
    assert "--arch v7_closed_c " in printed and "--steps 2200" in printed and "--stop-at-step 400" in printed
    assert "--grad-accum 2" in printed and "--nproc_per_node=4" in printed
    assert "v7_open_a" not in printed and "v7_framefree_b" not in printed and "run_v7_abc" not in printed
    run_v7_phase1.main(["--replay", str(tmp_path), "--dry-run"])
    replay = capsys.readouterr().out
    assert "--diag-replay" in replay and "--stop-at-step" not in replay
    (tmp_path / "metrics.rank0.jsonl").touch()
    with pytest.raises(SystemExit):
        run_v7_phase1.main(["--out-dir", str(tmp_path)])


def test_preflight_rejects_wrong_shards_and_gates_launch(tmp_path, monkeypatch):
    launcher = run_v7_phase1
    invoked = []
    monkeypatch.setattr(launcher.v7_suite, "validate_shards", lambda *_: None)
    monkeypatch.setattr(launcher.v7_suite, "read_result",
                        lambda _: {"tokenizer": "tiktoken-gpt2", "vocab_size": 50304})
    monkeypatch.setattr(launcher.v7_suite, "file_digest", lambda _: "different")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    def run(command, **kwargs):
        invoked.append(command)
        return launcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    args = ["--out-dir", str(tmp_path / "fresh"), "--data-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        launcher.main(args)
    assert not invoked
    monkeypatch.setattr(launcher.v7_suite, "file_digest", lambda p: launcher.DIGESTS[p.stem])
    launcher.main(args)
    test_cmd, train_cmd = invoked
    assert test_cmd[-1] == "--v7-long-only"
    assert train_cmd[train_cmd.index("--arch") + 1] == "v7_closed_c"
