"""Opt-in, synchronized V7-C training diagnostics. No changes to the update rule."""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .distributed import all_reduce_mean, barrier, unwrap_model
from .lie_ops import v7_stretch_metrics
from .triton_gauge_kernel import capture_v7_scan


def _snapshot(obj):
    # Keep the last good state on rank 0's device, without a disk write per step.
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _snapshot(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_snapshot(x) for x in obj)
    return obj


def _save(data, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def _write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _json_safe(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _rng(device):
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                python=random.getstate(), numpy=np.random.get_state())


def _restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _peaks(named):
    # A single host transfer per device. Unlike an L2 reduction, amax(abs)
    # stays finite for finite inputs and propagates NaNs.
    groups = {}
    for name, t in named:
        if t is not None:
            groups.setdefault(t.device, []).append((name, t.detach().abs().amax()))
    result = {}
    for pairs in groups.values():
        keys, peaks = zip(*pairs)
        result.update(zip(keys, torch.stack(peaks).tolist()))
    return result


def _gradients(model):
    return [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]


def _norm64(grads):
    if not grads:
        return 0.0
    norms = [torch.linalg.vector_norm(g.detach(), dtype=torch.float64) for _, g in grads]
    return torch.linalg.vector_norm(torch.stack(norms)).item()


def _location(value, reverse=False):
    t = value.detach()
    finite = torch.isfinite(t)
    if finite.all():
        i = int(t.abs().argmax())
    else:
        # First offending token in scan order, then batch/block/component.
        mask = (~finite).transpose(0, 1)
        if reverse:
            mask = mask.flip(0)
        index = list(np.unravel_index(int(mask.flatten().byte().argmax()), tuple(mask.shape)))
        if reverse:
            index[0] = t.size(1) - 1 - index[0]
        index[0], index[1] = index[1], index[0]
        return list(map(int, index))
    return list(map(int, np.unravel_index(i, tuple(t.shape))))


def _stats(t):
    flat = t.flatten()
    good = flat[torch.isfinite(flat)]
    result = {"nonfinite": flat.numel() - good.numel()}
    if good.numel():
        q = torch.quantile(good, good.new_tensor([0.5, 0.95, 0.99]))
        result.update(min=good.min().item(), mean=good.mean().item(), max=good.max().item(),
                      median=q[0].item(), p95=q[1].item(), p99=q[2].item())
    return result


class V7Diagnostics:
    """All ranks enter each check, including ranks with a locally finite step."""

    def __init__(self, args, ctx, model, opt, sched, start_step, end_step, tokens_per_step):
        self.args, self.ctx = args, ctx
        self.raw, self.opt, self.sched = unwrap_model(model), opt, sched
        self.root = Path(args.out_dir)
        self.layers = [i + 1 for i, layer in enumerate(self.raw.layers)
                       if getattr(layer.mixer, "closed_loop_mode", None) == "closed_loop_c"]
        if not self.layers:
            raise ValueError("Expected a V7 closed-loop model")
        self.start_step, self.end_step = start_step, end_step
        self.valid_steps, self.seconds, self.tokens = 0, 0.0, tokens_per_step
        self.phase2 = args.v7_lr_scope != "none"
        self.block_stats, self.mask = None, []
        if self.phase2:
            from .v7_block_intervention import parse_block_spec
            from .v7_block_stats import V7BlockStats
            self.block_stats = V7BlockStats(self.raw, self.layers)
            self.mask = parse_block_spec(args.v7_mask)
        self.replay = None
        if args.diag_replay:
            path = Path(args.diag_replay) / f"rank_{ctx.rank:03d}.pt"
            self.replay = torch.load(path, map_location="cpu", weights_only=False)
            if (self.replay["rank"] != ctx.rank or self.replay["step"] != start_step + 1
                    or len(self.replay["batches"]) != args.grad_accum):
                raise ValueError("Mismatched rank or step in diagnostic replay")
        self.shadow = None

    def resume(self, rng, seconds):
        _restore_rng(rng, self.ctx.device)
        self.valid_steps, self.seconds = self.start_step, seconds

    def save_progress(self, meta):
        """Save post-update state for continuation and evaluation. No replay masks here."""
        from data.pretrain_data import _sha256_file
        rng = _rng(self.ctx.device)
        states = [None] * self.ctx.world_size
        if self.ctx.distributed:
            dist.all_gather_object(states, rng)
        else:
            states[0] = rng
        if self.ctx.is_master:
            path = self.root / "base_latest.pt"
            info = dict(step=self.step, target_steps=self.args.steps, world_size=self.ctx.world_size,
                        run_id=self.args.run_id, scope=self.args.v7_lr_scope, scale=self.args.v7_lr_scale)
            tok = dict(name=meta["tokenizer"], vocab_size=meta["vocab_size"],
                       byte_level=meta.get("byte_level", False), hf_tokenizer=meta.get("hf_tokenizer"))
            _save(dict(**info, args=vars(self.args), config=self.raw.cfg.to_dict(), tokenizer_meta=tok,
                       rank_rng=states, train_time_s=self.seconds, model=self.raw.state_dict(),
                       optimizer=self.opt.state_dict(), scheduler=self.sched.state_dict()), path)
            _write_json(self.root / "phase2_progress.json", dict(**info, checkpoint_sha256=_sha256_file(path)))
        barrier(self.ctx)

    def save_bundle(self, folder, stage, bad):
        """The model precedes the named step, and each rank stores that step's actual inputs."""
        folder.mkdir(parents=True, exist_ok=True)
        _save(dict(rank=self.ctx.rank, step=self.step, micro=self.micro, stage=stage,
                   local_nonfinite=bad, rng=self.rng, batches=self.batches,
                   consumed_microbatches=(self.step - 1) * self.args.grad_accum),
              folder / f"rank_{self.ctx.rank:03d}.pt")
        if self.ctx.is_master:
            _save(dict(**self.shadow, step=self.step - 1, world_size=self.ctx.world_size,
                       args=vars(self.args), config=self.raw.cfg.to_dict()), folder / "pre_step.pt")
        if self.phase2:
            barrier(self.ctx)
            if self.ctx.is_master:
                _write_json(folder / "manifest.json", dict(
                    step=self.step, stage=stage, scope=self.args.v7_lr_scope, scale=self.args.v7_lr_scale,
                    mask=self.args.v7_mask, run_id=self.args.run_id, world_size=self.ctx.world_size))
            barrier(self.ctx)

    def state_tensors(self):
        for name, p in self.raw.named_parameters():
            yield "param." + name, p
            for key, tensor in self.opt.state.get(p, {}).items():
                if isinstance(tensor, torch.Tensor):
                    yield f"adam.{name}.{key}", tensor

    def begin(self, step, data_iter):
        self.started = time.perf_counter()
        self.step = step
        self.micro = 0
        self.scans = []
        self.record = dict(rank=self.ctx.rank, step=step, lr=self.opt.param_groups[0]["lr"], micros=[])
        if self.phase2:
            self.record["group_lrs"] = {group["name"]: group["lr"] for group in self.opt.param_groups}
        if self.replay is None:
            self.batches = [next(data_iter) for _ in range(self.args.grad_accum)]
        else:
            self.batches = self.replay["batches"]
            _restore_rng(self.replay["rng"], self.ctx.device)
        self.rng = _rng(self.ctx.device)
        if self.ctx.is_master:
            self.shadow = _snapshot(dict(model=self.raw.state_dict(), optimizer=self.opt.state_dict(),
                                         scheduler=self.sched.state_dict()))
        if step == self.start_step + 1:
            self.check("initial_state", _peaks(self.state_tensors()))
        if self.phase2 and not self.replay and step in self.args.v7_save_steps:
            self.save_bundle(self.root / "checkpoints" / f"step_{step:06d}", "scheduled", {})
            self.started = time.perf_counter()

    @contextmanager
    def capture(self, micro):
        self.micro = micro
        # Each subsequent layer consumes the preceding residual stream. In a
        # single eager forward/backward the VJPs therefore arrive in LIFO order.
        pending = []

        def observe(event, data):
            if event == "forward":
                scan = dict(layer=self.layers[len(pending)], micro=micro, forward=data)
                self.scans.append(scan)
                pending.append(scan)
            else:
                pending.pop()["backward"] = data

        mask_ctx = nullcontext()
        if self.mask:
            from .v7_block_intervention import mask_v7_feedback
            mask_ctx = mask_v7_feedback(self.raw, self.mask)
        stats_ctx = self.block_stats.capture(micro) if self.block_stats else nullcontext()
        with mask_ctx, stats_ctx, capture_v7_scan(observe):
            yield

    def scan_peaks(self, event):
        return _peaks((f"L{s['layer']}.{name}", t)
                      for s in self.scans if s["micro"] == self.micro
                      for name, t in s.get(event, {}).items())

    def forward(self, loss, out):
        values = self.scan_peaks("forward")
        scalars = dict(scaled_loss=loss.item(), ce_loss=out["ce_loss"].item(), wilson_loss=out["wilson_loss"].item())
        self.record["micros"].append(scalars)
        values.update(scalars)
        self.check("forward", values)

    def backward(self):
        values = self.scan_peaks("backward")
        expected = len(self.layers) * (self.micro + 1)
        if len(self.scans) != expected or any("backward" not in s for s in self.scans):
            raise RuntimeError("Missing closed-loop scan observation")
        param_peaks = _peaks(_gradients(self.raw))
        self.record["micros"][-1]["max_abs_param_grad"] = max(param_peaks.values(), default=0.0)
        values.update(param_peaks)
        self.check("backward", values)

    def before_clip(self):
        self.record["grad_norm_fp64"] = _norm64(_gradients(self.raw))

    def after_clip(self, norm):
        peaks = _peaks(_gradients(self.raw))
        self.record.update(grad_norm_fp32=norm.item(), max_abs_after_clip=max(peaks.values(), default=0.0))
        self.check("clip", dict(peaks, grad_norm_fp32=norm.item(), grad_norm_fp64=self.record["grad_norm_fp64"]))

    def check(self, stage, values):
        bad = {name: x for name, x in values.items() if not math.isfinite(x)}
        flag = torch.tensor(int(bool(bad)), device=self.ctx.device)
        if self.ctx.distributed:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if not flag.item():
            return
        self.record.update(stage=stage, micro=self.micro, local_nonfinite=bad)
        folder = self.root / "failure"
        self.save_bundle(folder, stage, bad)
        self.report("nonfinite")
        barrier(self.ctx)
        raise FloatingPointError(f"V7 nonfinite {stage} at step={self.step} micro={self.micro} "
                                 f"rank={self.ctx.rank} local={list(bad)[:5]} evidence={folder}")

    def finish(self, ce):
        self.record["ce_loss"] = ce
        if self.phase2 and self.ctx.is_master:
            from .v7_block_stats import layer_update_stats
            self.record["layer_updates"] = layer_update_stats(self.raw, self.shadow["model"])
        self.check("update", _peaks(self.state_tensors()))
        if self.phase2:
            global_ce = all_reduce_mean(ce, self.ctx)
            if self.ctx.is_master:
                # Every step, including the gaps between the expensive FTLE reports.
                update = dict(self.record, global_ce_loss=global_ce)
                with (self.root / "updates.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(_json_safe(update), allow_nan=False) + "\n")
        self.seconds += time.perf_counter() - self.started
        self.valid_steps += 1
        self.shadow = None
        if (self.step == self.end_step or self.valid_steps == 1 or self.step % self.args.diag_v7_every == 0
                or (self.phase2 and self.step in self.args.v7_save_steps)):
            reason = "running"
            if self.step == self.end_step:
                reason = "replayed" if self.replay else ("complete" if self.step == self.args.steps else "stop_at_step")
            self.report(reason)
            barrier(self.ctx)
        self.scans.clear()
        if self.block_stats:
            self.block_stats.clear()

    def report(self, reason):
        layers = []
        for scan in self.scans:
            metrics = v7_stretch_metrics(**scan["forward"])
            row = dict(layer=scan["layer"], micro=scan["micro"],
                       **{k: _stats(t) for k, t in metrics.items()})
            grads = scan.get("backward", {})
            row["max_abs"] = _peaks(grads.items())
            row["location"] = {name: _location(t, True) for name, t in grads.items()}
            if "adjoint" in grads:
                # Compare like with like: an FTLE maximum on a different
                # sample/block need not explain the observed peak adjoint.
                b, t, n = row["location"]["adjoint"]
                row["at_adjoint"] = {k: x[b, n].item() if x.ndim == 2 else x[b, t, n].item()
                                     for k, x in metrics.items()}
            row["bad_forward"] = {name: _location(t) for name, t in scan["forward"].items()
                                  if not torch.isfinite(t).all()}
            if self.block_stats:
                row["blocks"] = self.block_stats.blocks(scan, metrics)
            layers.append(row)
        valid_tokens = self.valid_steps * self.tokens
        summary = dict(reason=reason, step=self.step, target_steps=self.args.steps,
                       arch=self.args.arch, seed=self.args.seed, world_size=self.ctx.world_size,
                       valid_steps=self.valid_steps, valid_tokens=valid_tokens, valid_seconds=self.seconds,
                       valid_tok_s=valid_tokens / max(self.seconds, 1e-9))
        if reason == "nonfinite":
            summary.update(stage=self.record["stage"], micro=self.micro)
        if self.phase2:
            summary.update(scope=self.args.v7_lr_scope, scale=self.args.v7_lr_scale,
                           mask=self.args.v7_mask, run_id=self.args.run_id,
                           diag_replay=str(self.args.diag_replay) if self.replay else None)
        row = _json_safe(dict(**self.record, layers=layers) | summary)
        with (self.root / f"metrics.rank{self.ctx.rank}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        if self.ctx.is_master:
            _write_json(self.root / ("phase2_summary.json" if self.phase2 else "phase1_summary.json"), summary)
            print(f"[V7] {reason} step={self.step} norm32={row.get('grad_norm_fp32')} "
                  f"norm64={row.get('grad_norm_fp64')} valid_tok/s={summary['valid_tok_s']:.0f}", flush=True)
            for item in row["layers"]:
                stats = " ".join(f"{k}={item[k].get('max')}" for k in
                                 ("gamma_abs", "A_norm", "kappa", "log_sigma_max", "ftle"))
                print(f"  L{item['layer']} micro={item['micro']} maxima {stats} "
                      f"grad={item['max_abs']}", flush=True)
