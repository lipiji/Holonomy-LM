"""Regression tests for the V7 state tracking and causal measurement protocol."""

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "run_state_arena", Path(__file__).resolve().parents[1] / "scripts" / "run_state_arena.py"
)
arena = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arena)
CPU = torch.device("cpu")


@pytest.mark.parametrize("length", [2, 8, 16, 24, 48])
def test_quadruplets_flip_both_conditions_after_replaying_prefix(length):
    task = arena.DynAliasQuadTask()
    groups = task.sample_quadruplet_batches(64, length, random.Random(42 + 40000 + length), CPU)
    assert len(groups) == 4
    for i in range(64):
        xs = [x[i].tolist() for x, _ in groups]
        assert xs[0][1:5] == xs[1][1:5] != xs[2][1:5] == xs[3][1:5]
        assert xs[0][5:8] == xs[2][5:8] != xs[1][5:8] == xs[3][5:8]
        assert all(row[8:] == xs[0][8:] for row in xs)
        branches = []
        answers = set()
        for row, (_, target) in zip(xs, groups):
            assert len(row) == 5 + 3 * length + 8
            assert row[5] == task.OP_BIND_SWAP and row[-11] == task.OP_COND_STEP
            regs = row[1:5]
            bind = list(range(4))
            for pos in range(5, len(row) - 8, 3):
                op, a, b = row[pos:pos + 3]
                base = task.REG_BASE if op == task.OP_REG_SWAP else task.ALIAS_BASE
                if pos == len(row) - 11:
                    branches.append(regs[bind[a - base]] >= 4)
                task._apply_op(bind, regs, (op, a - base, b - base))
            answer = tuple(regs[bind[a - task.ALIAS_BASE]] for a in row[-7::2])
            assert target[i, -7::2].tolist() == list(answer)
            answers.add(answer)
        assert branches[0] == branches[3] != branches[1] == branches[2]
        assert len(answers) == 4


def test_invalid_counterfactual_lengths():
    with pytest.raises(ValueError):
        arena.VarExecBlindTask().sample_order_swap_pairs(1, 1, random.Random(42), CPU)
    with pytest.raises(ValueError):
        arena.DynAliasQuadTask().sample_quadruplet_batches(1, 1, random.Random(42), CPU)
    with pytest.raises(ValueError):
        arena.CondA5Task().sample_causal_swap_benchmark(1, 0, random.Random(42), CPU)


@pytest.mark.parametrize("length", [1, 8])
def test_causal_mask_selects_actual_final_instruction(length):
    task = arena.CondA5Task()
    x, y, cf, same, opp, mask = task.sample_causal_swap_benchmark(8, length, random.Random(7), CPU)
    assert x.shape[1] == 6 + length * 4 + 10
    assert mask.sum().item() == 8 * 4 and mask[:, -14:-10].all()
    assert torch.equal(x[mask], same[mask]) and torch.equal(x[mask], opp[mask])
    assert (y != cf).any(-1).all()
    if length == 1:
        pos = x[:, 6 + 2] - task.POS_BASE
        obj = x[:, 6 + 1]
        cond = [(v[torch.arange(8), 1 + pos] == obj) for v in (x, same, opp)]
        assert torch.equal(cond[0], cond[1]) and torch.equal(cond[0], ~cond[2])


def test_end_and_tail_respect_temporal_labels():
    targets = torch.tensor([[-100, 1, 2, 3, 4, 5], [1, 2, -100, 3, -100, -100]])
    preds = torch.tensor([[7, 0, 2, 3, 0, 5], [1, 2, 7, 3, 7, 7]])
    # Only one of two terminal states is correct despite two correct final coordinates.
    assert arena._batch_counts(preds, targets, terminal_only=True).tolist() == [6, 8, 1, 2, 0, 0]
    assert arena._batch_counts(preds, targets, terminal_only=False).tolist() == [6, 8, 2, 2, 2, 3]


def test_causal_flips_require_clean_exact_match_and_same_backend():
    # Row 0 already predicts the counterfactual. Rows 1 and 2 start correct.
    gold = torch.tensor([[1, -100, 2]] * 3)
    cf = torch.tensor([[2, -100, 1]] * 3)
    clean = torch.stack([cf[0], gold[1], gold[2]])
    same = clean.clone()
    opp = torch.stack([cf[0], cf[1], gold[2]])
    x = torch.zeros_like(gold)
    batch = (x, gold, cf, x + 1, x + 2, x.bool())

    class Model:
        cfg = SimpleNamespace(closed_loop_mode="closed_loop_c")

        def __call__(self, inp, *, cl_intervention, return_aux=False):
            # The intervention backend must also run clean and both donor traces.
            mode = cl_intervention["mode"]
            pred = clean
            if mode == "swap_frame":
                pred = same if cl_intervention["donor_frames"] == 1 else opp
            if return_aux:
                assert mode == "none"
            return {"logits": F.one_hot(pred.clamp_min(0), 3).float(), "cl_prev_frames": inp[0, 0].item()}

    stats = arena._causal_metrics(Model(), batch)
    assert stats["n_samples"] == 3 and stats["clean_correct_count"] == 2
    assert stats["counter_cond_target_em_pct"] == 66.67
    assert stats["counter_cond_flip_em_pct"] == 50.0
    assert stats["same_cond_flip_em_pct"] == 0.0 and stats["flip_gap_pp"] == 50.0
    same[2] = cf[2]
    stats = arena._causal_metrics(Model(), batch)
    assert stats["same_cond_flip_em_pct"] == 50.0 and stats["flip_gap_pp"] == 0.0
    clean = cf
    stats = arena._causal_metrics(Model(), batch)
    assert stats["clean_correct_count"] == 0
    for key in ("counter_cond_flip_em_pct", "same_cond_flip_em_pct", "flip_gap_pp"):
        assert stats[key] is None


def test_arena_time_and_metadata_exclude_eval(tmp_path, monkeypatch):
    output = tmp_path / "arena.json"
    monkeypatch.setattr(sys, "argv", [
        "arena", "--task", "cond_a5", "--archs", "v7_open_a", "--preset", "tiny",
        "--steps", "1", "--batch-size", "1", "--eval-batches", "1", "--seed", "17",
        "--device", "cpu", "--out", str(output),
    ])
    monkeypatch.setattr(arena.CondA5Task, "default_lengths", lambda self: (1, [1]))
    clock = {"now": 1.}
    original = arena.CondA5Task.sample_batch

    def timed_batch(*args):
        clock["now"] += 5. if clock["now"] == 1. else 12.
        return original(*args)

    monkeypatch.setattr(arena.CondA5Task, "sample_batch", timed_batch)
    monkeypatch.setattr(arena, "_sync_time", lambda device: clock["now"])
    arena.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert (result["seed"], result["steps"], result["batch_size"]) == (17, 1, 1)
    a = result["tasks"]["cond_a5"]["archs"]["v7_open_a"]
    assert a["train_time_s"] == 5.0 and a["eval_time_s"] == 12.0
    assert a["d_ff"] == 768 and a["v62_d_ff"] == 832
    assert a["end_acc_pct"] == a["exact_all4_pct"]
    assert a["tail_q4_acc_pct"] == {}
    assert "counter_cond_flip_em_pct" not in a["causal_interventions"]["1"]


def test_failed_json_write_preserves_previous_output(tmp_path):
    path = tmp_path / "arena.json"
    path.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError):
        arena._save_summary(path, {"bad": float("nan")})
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]
