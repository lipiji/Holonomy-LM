"""Phase 2A/2C on two real CPU ranks, including a fresh process restart."""

import hashlib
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
try:
    import train_base
finally:
    sys.path.pop(0)


def _worker(rank, jobs):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", USE_LIBUV="0")
    torch.set_num_threads(1)
    for port, argv in jobs:
        os.environ["MASTER_PORT"] = str(port)
        sys.argv = argv
        train_base.main()
        assert not dist.is_initialized()


def _run(data, *jobs):
    commands = []
    for dest, extra in jobs:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        commands.append((port, [
            "train_base.py", "--arch", "v7_closed_c", "--preset", "nano", "--device", "cpu",
            "--data-dir", str(data), "--out-dir", str(dest), "--run-id", "paired-ddp",
            "--seq-len", "8", "--batch-size", "1", "--grad-accum", "2", "--lr", "6e-4",
            "--steps", "4", "--diag-v7-every", "2", "--v7-lr-scope", "gamma",
            "--v7-save-steps", "2", *extra,
        ]))
    torch.multiprocessing.spawn(_worker, args=(commands,), nprocs=2)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _rows(folder, name):
    return [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_phase2_continuation_and_paired_replay(tmp_path):
    np.arange(128, dtype=np.uint16).tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps(dict(tokenizer="test", vocab_size=128, train_tokens=128)))
    train, clean, masked = (tmp_path / name for name in ("train", "clean", "masked"))
    _run(tmp_path, (train, ["--stop-at-step", "2"]))

    bundle = train / "checkpoints/step_000002"
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["step"] == 2 and manifest["stage"] == "scheduled" and manifest["world_size"] == 2
    prior = _load(bundle / "pre_step.pt")
    assert prior["step"] == prior["scheduler"]["last_epoch"] == 1
    assert prior["optimizer"]["state"] and len(prior["optimizer"]["param_groups"]) == 4
    first_batches = []
    for rank in range(2):
        evidence = _load(bundle / f"rank_{rank:03d}.pt")
        assert evidence["rank"] == rank and evidence["step"] == 2
        assert evidence["consumed_microbatches"] == len(evidence["batches"]) == 2
        first_batches.append(evidence["batches"][0][0])
    assert not torch.equal(*first_batches)

    latest = train / "base_latest.pt"
    progress = _load(latest)
    assert progress["step"] == progress["scheduler"]["last_epoch"] == 2
    assert len(progress["rank_rng"]) == 2
    assert not torch.equal(*(rng["cpu"] for rng in progress["rank_rng"]))
    before = {p.name: hashlib.sha256(p.read_bytes()).digest() for p in bundle.iterdir()}
    replay = ["--diag-replay", str(bundle)]
    # Restart DDP, resume at step 3 and then compare two replays of step 2.
    _run(tmp_path, (train, ["--resume", str(latest)]), (clean, replay), (masked, replay + ["--v7-mask", "3:0"]))
    assert before == {p.name: hashlib.sha256(p.read_bytes()).digest() for p in bundle.iterdir()}
    final = _load(latest)
    assert final["step"] == final["scheduler"]["last_epoch"] == 4
    assert all(item["step"].item() == 4 for item in final["optimizer"]["state"].values())
    updates = _rows(train, "updates.jsonl")
    assert [u["step"] for u in updates] == [1, 2, 3, 4]
    assert all(u["layer_updates"]["L3.cl_gamma_proj"]["delta_norm"] > 0 for u in updates)
    assert [u["group_lrs"]["gamma_decay"] for u in updates] == pytest.approx(
        [6e-5 * step / 5 for step in range(1, 5)])
    for folder in (clean, masked):
        assert not (folder / "base_latest.pt").exists()
        assert not (folder / "checkpoints").exists()
    for rank in range(2):
        name = f"metrics.rank{rank}.jsonl"
        rows = _rows(train, name)
        assert rows[-1]["reason"] == "complete" and rows[-1]["valid_tokens"] == 4 * 2 * 2 * 8
        original, = [row for row in rows if row["step"] == 2]
        baseline, = _rows(clean, name)
        muted, = _rows(masked, name)
        assert baseline["reason"] == muted["reason"] == "replayed"
        assert baseline["rank"] == muted["rank"] == rank
        assert baseline["step"] == muted["step"] == 2
        assert baseline["ce_loss"] == pytest.approx(original["ce_loss"])
        assert baseline["grad_norm_fp64"] == pytest.approx(original["grad_norm_fp64"])
        assert muted["mask"] == "3:0"
        assert len(original["layers"]) == len(baseline["layers"]) == len(muted["layers"]) == 2
        for source, control, ablation in zip(original["layers"], baseline["layers"], muted["layers"]):
            assert source["blocks"] == control["blocks"]
            assert control["blocks"][0]["gamma_abs_max"] > 0
            assert ablation["blocks"][0]["gamma_abs_max"] == 0
            assert control["blocks"][1]["gamma_abs_max"] == ablation["blocks"][1]["gamma_abs_max"]
