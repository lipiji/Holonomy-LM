"""Phase 2A changes the AdamW step size only for the requested V7 projections."""

import copy
import math
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from train_base import build_optimizer
finally:
    sys.path.pop(0)

from holonomy_lm.models import build_model

CPU = torch.device("cpu")
LR = 6e-4
WD = 0.1


@pytest.mark.parametrize("scope", ["gamma", "feedback"])
def test_exact_projection_subset_and_decay_on_wrapped_small(scope):
    # Test the real 57M topology and DDP prefix without allocating the weights.
    wrapped = nn.Module()
    with torch.device("meta"):
        wrapped.module = build_model("v7_closed_c", preset="small")
    base = build_optimizer(wrapped, LR, WD, CPU)
    scoped = build_optimizer(wrapped, LR, WD, CPU, v7_lr_scope=scope)
    assert len(base.param_groups) == 2 and all("name" not in g for g in base.param_groups)
    assert [g["name"] for g in scoped.param_groups] == [
        "base_decay", "base_no_decay", f"{scope}_decay", f"{scope}_no_decay",
    ]
    names = {p: k for k, p in wrapped.named_parameters() if p.requires_grad}
    decay = {p: g["weight_decay"] for g in base.param_groups for p in g["params"]}
    assert set(decay) == set(names)
    expected = {"cl_gamma_proj.weight", "cl_gamma_proj.bias"}
    if scope == "feedback":
        expected.update(["cl_u_proj.weight", "cl_p_proj.weight"])
    expected = {f"module.layers.{idx}.mixer.{field}" for idx in (2, 6) for field in expected}
    seen = []
    for group in scoped.param_groups:
        for p in group["params"]:
            seen.append(names[p])
            slow = names[p] in expected
            assert group["lr"] == (LR * 0.1 if slow else LR)
            assert group["weight_decay"] == decay[p]
            if slow:
                assert group["weight_decay"] == (0.0 if names[p].endswith(".bias") else WD)
    assert len(seen) == len(set(seen)) == len(names)
    assert expected.issubset(seen)


def _tiny():
    model = nn.Module()
    model.cl_gamma_proj = nn.Linear(2, 2)
    model.cl_p_proj = nn.Linear(2, 2, bias=False)
    model.cl_u_proj = nn.Linear(2, 2, bias=False)
    model.cl_gamma_proj_aux = nn.Linear(2, 2)
    model.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
    return model.double()


@pytest.mark.parametrize("scope", ["gamma", "feedback"])
def test_first_adamw_update_is_proportional_for_selected_parameters(scope):
    base = _tiny()
    branch = copy.deepcopy(base)
    before = {name: p.detach().clone() for name, p in base.named_parameters()}
    for model, kind in ((base, "none"), (branch, scope)):
        optimizer = build_optimizer(model, LR, WD, CPU, v7_lr_scope=kind)
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        optimizer.step()
    for name, param in branch.named_parameters():
        delta = dict(base.named_parameters())[name] - before[name]
        selected = name.startswith("cl_gamma_proj.") or (
            scope == "feedback" and name.startswith(("cl_p_proj.", "cl_u_proj."))
        )
        torch.testing.assert_close(param - before[name], delta * (0.1 if selected else 1), atol=1e-15, rtol=0)
    assert torch.equal(branch.frozen, before["frozen"])


def test_lambda_schedule_and_restored_optimizer_keep_ratio():
    def schedule(step):
        if step < 110:
            return (step + 1) / 110
        return 0.55 + 0.45 * math.cos(math.pi * (step - 110) / 2090)

    def make(model):
        opt = build_optimizer(model, LR, WD, CPU, v7_lr_scope="gamma", v7_lr_scale=0.2)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedule)

    model = _tiny()
    opt, sched = make(model)
    for step in range(180):
        base_rate = LR * schedule(step)
        assert sched.get_last_lr() == pytest.approx([base_rate] * 2 + [base_rate * 0.2] * 2)
        for p in model.parameters():
            p.grad = torch.full_like(p, 0.125)
        opt.step()
        sched.step()
    restored = copy.deepcopy(model)
    opt2, sched2 = make(restored)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    sched2.load_state_dict(sched.state_dict())
    for m, o, s in ((model, opt, sched), (restored, opt2, sched2)):
        for p in m.parameters():
            p.grad = torch.full_like(p, -0.25)
        o.step()
        s.step()
    assert sched2.get_last_lr() == sched.get_last_lr()
    assert all(torch.equal(x, y) for x, y in zip(model.parameters(), restored.parameters()))


def test_invalid_or_missing_lr_target_is_rejected():
    for kwargs in ({"v7_lr_scope": "bogus"}, {"v7_lr_scale": float("nan")}, {"v7_lr_scale": 0}):
        with pytest.raises(ValueError):
            build_optimizer(_tiny(), LR, WD, CPU, **kwargs)
    with pytest.raises(ValueError, match="No trainable"):
        build_optimizer(nn.Linear(2, 2), LR, WD, CPU, v7_lr_scope="feedback")
