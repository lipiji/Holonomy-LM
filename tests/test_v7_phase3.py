"""Phase 3 uses new lengths, matched initialization, all clean batches and paired seeds."""

import json
from pathlib import Path
import random
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import run_state_arena as arena
    import run_v7_phase3 as phase3
finally:
    sys.path.pop(0)


def test_seeded_shared_weights_include_post_projection_layers_and_preserve_gamma():
    def initial(arch, seed=42):
        return arena._arena_model(phase3.ARCHS[arch], "nano", 24, seed, True).state_dict()

    rng = torch.get_rng_state()
    a, b, c, c0 = map(initial, ("A", "B", "C", "C0"))
    assert torch.equal(torch.get_rng_state(), rng)
    assert a.keys() < b.keys() == c.keys() == c0.keys()
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    assert all(torch.equal(v, c[k]) for k, v in b.items())
    changed = [k for k, v in c.items() if not torch.equal(v, c0[k])]
    assert changed and all(k.endswith(".cl_gamma_proj.bias") and not c0[k].any() for k in changed)
    different_seed = initial("C", seed=43)
    assert any(not torch.equal(v, different_seed[k]) for k, v in a.items())
    assert arena._feedback_seed(42) != 42
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(arena._feedback_seed(42))
        projections = arena.build_model("v7_closed_c", preset="nano", vocab_size=24).state_dict()
        assert all(torch.equal(c[k], projections[k]) for k in c.keys() - a.keys())


def test_train_schedule_balances_steps_reproducibly():
    lengths = [1, 2, 3, 4]
    schedule = arena._train_schedule(lengths, 11, 42)
    assert schedule == arena._train_schedule(lengths, 11, 42)
    assert len(schedule) == 11
    assert sorted(schedule[:4]) == sorted(schedule[4:8]) == lengths
    assert len(set(schedule[8:])) == 3
    assert arena._train_schedule([2], 3, 42) == [2, 2, 2]


@pytest.mark.parametrize("task,course", [("cond_a5", "mix"), ("dyn_alias_quad", "2")])
def test_cpu_course_and_all_batch_geometry(task, course, monkeypatch, tmp_path):
    output = tmp_path / "arena.json"
    monkeypatch.setattr(sys, "argv", [
        "arena", "--task", task, "--course", course, "--align-v7-init", "--archs", "v7_closed_c",
        "--preset", "nano", "--steps", "4", "--batch-size", "1", "--eval-batches", "2",
        "--device", "cpu", "--out", str(output),
    ])
    arena.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    info = result["tasks"][task]
    assert info["train_steps_by_length"] == (dict.fromkeys("1234", 1) if course == "mix" else {"2": 4})
    assert info["eval_lengths"] == [1, 2, 4, 8, 16]
    data = info["archs"]["v7_closed_c"]
    geometry = data["v7_geom_by_length"]
    counts = []
    for L in info["eval_lengths"]:
        tokens = 16 + 4 * L if task == "cond_a5" else 13 + 3 * L
        counts.append(2 * 8 * tokens)  # two clean batches, eight SO(4) generators in nano
        assert geometry[str(L)]["sample_count"] == counts[-1]
    pooled = data["v7_geom_stats"]
    assert pooled["sample_count"] == sum(counts)
    assert pooled["jacobian_mean"] == pytest.approx(
        sum(row["sample_count"] * row["jacobian_mean"] for row in geometry.values()) / sum(counts)
    )
    if task == "cond_a5":
        causal = data["causal_interventions"]
        assert set(causal) == {"1", "2", "4", "8"}
        for stats in causal.values():
            assert {"zero_gamma_em_pct", "identity_frame_em_pct", "same_cond_swap_em_pct",
                    "counter_cond_target_em_pct", "counter_cond_flip_count"} <= stats.keys()
    else:
        assert data["quadruplet_em_pct"]["1"] is None
        assert data["quadruplet_em_pct"]["2"] is not None
    rows = phase3.aggregate([result])
    assert len(rows) == 5
    assert rows[0]["metrics"]["end_acc_pct"]["std"] is None
    assert "N/A" in phase3.markdown(rows)


@pytest.mark.parametrize("length", [1, 2])
def test_short_causal_donors_flip_the_actual_condition(length):
    task = arena.CondA5Task()
    x, y, cf, same, opposite, mask = task.sample_causal_swap_benchmark(64, length, random.Random(4), torch.device("cpu"))
    assert torch.equal(x[mask], same[mask]) and torch.equal(x[mask], opposite[mask])
    assert (y != cf).any(-1).all()

    def replay(tokens):
        state = tokens[1:6].tolist()
        if length == 2:
            code, a, b, c = tokens[6:10].tolist()
            first = a if code == task.OP_COND_ROT3 else a - task.POS_BASE
            task._apply_op(state, (code, first, b - task.POS_BASE, c - task.POS_BASE))
        return state[int(tokens[-12]) - task.POS_BASE] == int(tokens[-13])

    for clean, matching, opposed in zip(x, same, opposite):
        assert replay(clean) == replay(matching) != replay(opposed)


def test_seed_aggregation_uses_valid_seed_denominators_and_groups():
    def result(seed, end, gap, course="mix"):
        metrics = {"eval_acc_pct": {"4": 45}, "end_acc_pct": {"4": end},
                   "causal_interventions": {"4": {"n_samples": 10, "clean_correct_count": 0 if gap is None else 4,
                                                   "clean_em_pct": 0 if gap is None else 40, "flip_gap_pp": gap}},
                   "v7_geom_by_length": {}}
        task = {"eval_lengths": [4], "archs": {"v7_closed_c": metrics}}
        return {"task": "cond_a5", "course": course, "archs": ["v7_closed_c"],
                "seed": seed, "tasks": {"cond_a5": task}}

    samples = [result(42, 0, None), result(43, 10, 25), result(44, 20, -25), result(42, 1, None, "4")]
    mixed, fixed = phase3.aggregate(samples)
    assert mixed["metrics"]["end_acc_pct"] == {"n": 3, "mean": 10, "std": 10}
    assert mixed["metrics"]["flip_gap_pp"] == {"n": 2, "mean": 0, "std": pytest.approx(25 * 2 ** 0.5)}
    assert fixed["metrics"]["flip_gap_pp"] == {"n": 0, "mean": None, "std": None}
    assert mixed["totals"] == {"n_samples": 30, "clean_correct_count": 8}
    assert "8 / 30" in phase3.markdown([mixed, fixed])
    with pytest.raises(ValueError, match="Duplicate seed"):
        phase3.aggregate([samples[0], samples[0]])


def test_isolated_launch_expansion_keeps_identical_jobs_and_no_historical_training(tmp_path, monkeypatch, capsys):
    base = ["--out-root", str(tmp_path)]
    folder, jobs = phase3.make_jobs(phase3.parse_args(base))
    assert len(jobs) == 12
    for path, cmd in jobs.items():
        assert Path(cmd[2]).name == "run_state_arena.py" and "--align-v7-init" in cmd
        assert cmd[cmd.index("--task") + 1] in {"cond_a5", "dyn_alias_quad"}
        assert cmd[cmd.index("--course") + 1] in {"1", "2", "4"}
        assert cmd[cmd.index("--archs") + 1] in {"v7_open_a", "v7_closed_c"}
        assert path.is_relative_to(folder)
    expanded = base + ["--archs", "A", "B", "C", "C0", "--courses", "1", "2", "4", "mix", "--seeds", "42", "43"]
    folder2, more_jobs = phase3.make_jobs(phase3.parse_args(expanded))
    assert folder2 == folder and len(more_jobs) == 64
    assert all(more_jobs[k] == v for k, v in jobs.items())
    assert phase3.make_jobs(phase3.parse_args(base + ["--steps", "100"]))[0] != folder
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert phase3._devices("cuda") == ["2", "5"]
    phase3.main(base + ["--dry-run", "--archs", "C", "--courses", "mix"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all("--archs v7_closed_c " in line for line in lines)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [["--courses", "8"], ["--tasks", "mqar_overwrite"], ["--seeds", "42", "42"]])
def test_driver_rejects_invalid_or_duplicate_trials(args):
    with pytest.raises(SystemExit):
        phase3.parse_args(args)
