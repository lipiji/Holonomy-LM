"""Phase 2C saved-input replay must match the actual training forward exactly on CPU."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest
import torch

from holonomy_lm import v7_diagnostics
from holonomy_lm.offline.bundle import OfflineBundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import analyze_v7_offline as cli
    import train_base
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp("offline")
    np.arange(120, dtype=np.uint16).tofile(root / "train.bin")
    (root / "meta.json").write_text(json.dumps(dict(tokenizer="test", vocab_size=128, train_tokens=120)))
    capture = v7_diagnostics.capture_v7_scan
    expected = []

    def observe(callback):
        def both(event, tensors):
            if event == "forward":
                expected.append({k: v.clone() for k, v in tensors.items()})
            callback(event, tensors)
        return capture(both)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(v7_diagnostics, "capture_v7_scan", observe)
        m.setattr(sys, "argv", [
            "train_base.py", "--arch", "v7_closed_c", "--preset", "nano", "--device", "cpu",
            "--data-dir", str(root), "--out-dir", str(root / "train"), "--run-id", "demo",
            "--seq-len", "8", "--batch-size", "2", "--grad-accum", "2", "--steps", "2",
            "--diag-v7-every", "2", "--v7-lr-scope", "gamma", "--v7-save-steps", "2",
        ])
        train_base.main()
    assert len(expected) == 4
    return root / "train/checkpoints/step_000002", expected[2:]


def _hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in folder.iterdir()}


def _state():
    return (torch.get_rng_state().numpy().tobytes(), random.getstate(),
            np.random.get_state()[1].tobytes(), np.random.get_state()[2:])


def test_replay_is_read_only_and_matches_both_training_microbatches(recorded, monkeypatch):
    root, expected = recorded
    hashes = _hashes(root)
    before = _state()
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("optimizer in offline replay"))
    monkeypatch.setattr(torch.Tensor, "backward", lambda *a, **kw: pytest.fail("offline backward"))
    bundle = OfflineBundle(root, torch.device("cpu"))
    assert bundle.info["layers"] == [3] and bundle.info["blocks"] == 8
    assert bundle.info["step"] == 2 and bundle.info["scope"] == "gamma"
    assert not bundle.info["bf16"] and not bundle.info["triton"]
    json.dumps(bundle.info, allow_nan=False)
    scans = bundle.scans()
    for i, ref in enumerate(expected):
        rank, micro, layer, actual = next(scans)
        assert _state() == before and torch.is_grad_enabled()
        assert (rank, micro, layer) == (0, i, 3)
        assert actual.keys() == ref.keys()
        assert all(not v.requires_grad and v.dtype == torch.float32 and torch.equal(v, ref[k])
                   for k, v in actual.items())
    assert not list(scans)
    assert hashes == _hashes(root)
    for ranks in ([], [-1], [1], [0, 0]):
        with pytest.raises(ValueError, match="ranks"):
            list(bundle.scans(ranks))


def test_collect_multiple_rank_files_without_ddp(recorded, tmp_path):
    folder = shutil.copytree(recorded[0], tmp_path / "example")
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(dict(manifest, world_size=2)))
    state = torch.load(folder / "pre_step.pt", weights_only=False)
    torch.save(dict(state, world_size=2), folder / "pre_step.pt")
    evidence = torch.load(folder / "rank_000.pt", weights_only=False)
    torch.save(dict(evidence, rank=1, batches=evidence["batches"][::-1]), folder / "rank_001.pt")
    bundle = OfflineBundle(folder, torch.device("cpu"))
    traces = list(bundle.scans([1, 0]))
    assert [item[:3] for item in traces] == [(1, 0, 3), (1, 1, 3), (0, 0, 3), (0, 1, 3)]
    assert torch.equal(traces[0][-1]["gen"], recorded[1][1]["gen"])
    assert not torch.equal(traces[0][-1]["gen"], traces[2][-1]["gen"])


def test_inconsistent_rank_shapes_and_masks_are_rejected(recorded, tmp_path):
    folder = shutil.copytree(recorded[0], tmp_path / "sample")
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    for edits in (dict(mask="3:1"), dict(scope="feedback"), dict(step=1), dict(run_id="other")):
        path.write_text(json.dumps(dict(manifest, **edits)))
        with pytest.raises(ValueError):
            OfflineBundle(folder, torch.device("cpu"))
    path.write_text(json.dumps(manifest))
    path = folder / "rank_000.pt"
    orig = torch.load(path, weights_only=False)
    for edits in (dict(rank=1), dict(step=1), dict(batches=[]), dict(consumed_microbatches=0)):
        torch.save(dict(orig, **edits), path)
        with pytest.raises(ValueError, match="rank"):
            OfflineBundle(folder, torch.device("cpu"))
    x, y = orig["batches"][0]
    orig["batches"][0] = x[:, :-1], y[:, :-1]
    torch.save(orig, path)
    with pytest.raises(ValueError, match="Invalid LM window"):
        OfflineBundle(folder, torch.device("cpu"))


def test_cli_replays_training_and_reuses_checked_outputs(recorded, tmp_path, monkeypatch, capsys):
    source = recorded[0]
    before = _hashes(source)
    output = tmp_path / "summary"
    args = [str(source.parent.parent), "--steps", "2", "--arms", "gamma", "--out", str(output),
            "--device", "cpu", "--lengths", "1", "4", "--shuffles", "5", "--seed", "59"]
    cli.main([*args, "--dry-run"])
    assert not output.exists()
    assert "gamma step=2" in capsys.readouterr().out
    cli.main(args)
    summary, = output.glob("*/summary.json")
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["matched_blocks"] == 16 and data["training_max_error"] < 1e-10
    assert data["reference_max_error"] < 1e-10 and data["rows"] == 96
    assert data["ranks"] == [0] and data["lengths"] == [1, 4, 8]
    assert data["options"]["triton_enabled"] is False
    assert (output / "summary.md").is_file()
    with (output / "blocks.csv").open(encoding="utf-8-sig") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 24 and all(row["samples"] == "4" for row in table)
    perms = json.loads((summary.parent / "permutations.json").read_text())
    assert sorted(perms["8"][2]) == list(range(8))
    trace = summary.parent / "trajectories.jsonl.gz"
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 96 and {r["micro"] for r in rows} == {0, 1}
    assert all(len(r["shuffled_ftle"]) == len(r["direct_shuffled_ftle"]) == len(r["shuffled_cross"]) == 5
               for r in rows)
    assert len({(r["rank"], r["micro"], r["sample"], r["block"], r["length"]) for r in rows}) == 96
    cli.main([*args, "--shuffles", "6"])
    assert len(list(output.glob("*/summary.json"))) == 2
    monkeypatch.setattr(cli, "OfflineBundle", lambda *_: pytest.fail("cache hit must not replay"))
    cli.main(args)
    assert "[reuse]" in capsys.readouterr().out and _hashes(source) == before
    orders = summary.parent / "permutations.json"
    previous = orders.read_bytes()
    orders.write_text("{}")
    with pytest.raises(ValueError, match="cached"):
        cli.main(args)
    orders.write_bytes(previous)
    trace.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="cached"):
        cli.main(args)


def test_cli_refuses_bad_inputs_and_writes_outside_the_source(recorded, tmp_path):
    folder = recorded[0]
    args = [str(folder), "--out", str(tmp_path / "analysis"), "--dry-run"]
    for invalid in (["--shuffles", "0"], ["--ranks", "0", "0"], ["--lengths", "0"],
                    ["--gamma-eps", "nan"], ["--seed", str(2**32)]):
        with pytest.raises(SystemExit):
            cli.main(args + invalid)
    for invalid in (["--out", str(folder / "side-effect")], ["--out", str(folder.parent.parent)],
                    ["--out", str(folder.parent / "step_000003" / "bad")], ["--ranks", "1"],
                    ["--steps", "3"], ["--arms", "feedback"]):
        with pytest.raises(ValueError):
            cli.main(args + invalid)
    assert not (folder / "side-effect").exists()
    partial = tmp_path / "broken"
    partial.mkdir()
    shutil.copyfile(folder / "manifest.json", partial / "manifest.json")
    with pytest.raises(ValueError, match="pre_step.pt"):
        cli.main([str(partial), "--dry-run"])


def test_cli_skips_incomplete_siblings_and_preserves_unrelated_reports(recorded, tmp_path, capsys):
    root = tmp_path / "phase2"
    shutil.copytree(recorded[0], root / "gamma/checkpoints/step_000002")
    (root / "feedback/checkpoints/step_000001").mkdir(parents=True)
    output = tmp_path / "out"
    args = [str(root), "--steps", "2", "--arms", "gamma", "--out", str(output), "--dry-run"]
    cli.main(args)
    captured = capsys.readouterr()
    assert "gamma step=2" in captured.out and "step_000001" in captured.err
    with pytest.raises(ValueError, match="separate"):
        cli.main([*args, "--out", str(root / "feedback/checkpoints/step_000001")])
    output.mkdir()
    (output / "summary.md").write_text("training summary")
    with pytest.raises(ValueError, match="separate"):
        cli.main(args)
    assert (output / "summary.md").read_text() == "training summary"


def test_both_experiment_arms_share_orders_and_ignore_unrelated_training_logs(recorded, tmp_path):
    root, output = tmp_path / "phase2", tmp_path / "analysis"
    for arm in ("gamma", "feedback"):
        folder = shutil.copytree(recorded[0], root / arm / "checkpoints/step_000002")
        meta = folder / "manifest.json"
        info = json.loads(meta.read_text())
        meta.write_text(json.dumps(dict(info, scope=arm)))
        state = torch.load(folder / "pre_step.pt", map_location="cpu", weights_only=False)
        state["args"]["v7_lr_scope"] = arm
        torch.save(state, folder / "pre_step.pt")
        # Neither an unrelated run nor a partially written trailing row is a reference.
        log = root / arm / "metrics.rank0.jsonl"
        log.write_text(json.dumps(dict(info, rank=0, scope=arm, run_id="other")) + "\n{")
    cli.main([str(root), "--device", "cpu", "--out", str(output), "--shuffles", "3"])
    left, right = sorted(output.glob("*/summary.json"))
    assert (left.parent / "permutations.json").read_bytes() == (right.parent / "permutations.json").read_bytes()
    a, b = [json.loads(path.read_text(encoding="utf-8")) for path in (left, right)]
    assert a["info"]["scope"] == "feedback" and b["info"]["scope"] == "gamma"
    assert a["blocks"] == b["blocks"] and a["lengths"] == [8]
    assert a["matched_blocks"] == b["matched_blocks"] == 0
    assert a["training_max_error"] is b["training_max_error"] is None
    report = (output / "summary.md").read_text(encoding="utf-8")
    assert "rank/微批/样本" in report and "feedback" in report and "gamma" in report


def test_nonfinite_scan_fails_with_coordinates(recorded):
    bundle = OfflineBundle(recorded[0], torch.device("cpu"))
    with torch.no_grad():
        bundle._model.layers[2].mixer.cl_gamma_proj.bias.fill_(float("nan"))
    before = _state()
    with pytest.raises(FloatingPointError, match=r"rank=0, micro=0, layer=3: .*gamma_fb"):
        next(bundle.scans())
    assert before == _state()
