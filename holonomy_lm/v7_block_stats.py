"""Read-only Phase 2C probes. All block indices are local to the rotating heads."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F


def _positions(x, reverse=False):
    """One (sample, time) per block. Nonfinite entries take precedence in scan order."""
    b, t, _ = x.shape
    peak = x.abs().flatten(0, 1).argmax(dim=0)
    bad = ~x.isfinite().transpose(0, 1)
    first = (bad.flip(0) if reverse else bad).flatten(0, 1).int().argmax(dim=0)
    first_t = t - 1 - first // b if reverse else first // b
    idx = torch.where(bad.any(dim=(0, 1)), (first % b) * t + first_t, peak)
    return idx // t, idx % t


def _rows(columns):
    # Batch transfer for all blocks. Each input column has shape (N,).
    values = torch.stack([v.double() for v in columns.values()], dim=1).tolist()
    return [dict(zip(columns, row)) for row in values]


class V7BlockStats:
    """Pair the gamma projection at forward time with the exact scan's observations."""

    def __init__(self, raw, layers):
        self.mixers = {i: raw.layers[i - 1].mixer for i in layers}
        self.sources = {}

    @torch.no_grad()
    def _observe(self, key, module, inputs):
        # Retain only reductions and the small (B,T,N) bias-free projection.
        # The actual gamma may include BF16 rounding or a replay intervention.
        h = inputs[0].detach()
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h, w = h.float(), module.weight.float()
            self.sources[key] = (h.norm(dim=-1), w.norm(dim=-1),
                                 module.bias.detach().float().clone(), F.linear(h, w))

    @contextmanager
    def capture(self, micro):
        handles = []
        try:
            for layer, mixer in self.mixers.items():
                observe = partial(self._observe, (layer, micro))
                handles.append(mixer.cl_gamma_proj.register_forward_pre_hook(observe))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def clear(self):
        self.sources.clear()

    @torch.no_grad()
    def blocks(self, scan, metrics):
        """Summarize each block and keep peak coordinates on their own trajectories."""
        layer = scan["layer"]
        h_norm, w_norm, bias, projection = self.sources[layer, scan["micro"]]
        gamma = scan["forward"]["gamma_fb"]
        ftle = metrics["ftle"]
        n = torch.arange(gamma.shape[-1], device=gamma.device)
        indices = {"at_gamma": _positions(gamma)}
        columns = {
            "ftle_max": ftle.amax(0), "ftle_mean": ftle.mean(0),
            "ftle_max_sample": ftle.argmax(0), "ftle_nonfinite": (~ftle.isfinite()).sum(0),
            "weight_norm": w_norm, "bias": bias, "input_norm_max": h_norm.amax().expand_as(bias),
            "projection_abs_max": projection.abs().amax((0, 1)),
            "gamma_abs_max": gamma.abs().amax((0, 1)),
            "A_norm_max": metrics["A_norm"].amax((0, 1)),
            "kappa_max": metrics["kappa"].amax((0, 1)),
            "J_min": metrics["J"].amin((0, 1)),
        }
        grads = scan.get("backward", {})
        amplitudes = {}
        if grads:
            def pair_peak(name):
                left = grads[name + "L"].abs().amax(-1)
                right = grads[name + "R"].abs().amax(-1)
                return torch.maximum(left, right)

            amplitudes = {"dC": pair_peak("dC"), "dq": pair_peak("dq"),
                          "dgen": grads["dgen"].abs().amax(-1), "adjoint": grads["adjoint"]}
            indices["at_adjoint"] = _positions(grads["adjoint"], reverse=True)
            columns["adjoint_max"] = grads["adjoint"].amax((0, 1))

        rows = _rows(columns)
        for block, row in enumerate(rows):
            row.update(n=block, head=block // self.mixers[layer].n_blocks,
                       ftle_max_sample=int(row["ftle_max_sample"]), ftle_nonfinite=int(row["ftle_nonfinite"]))

        # The peak of dC over a microbatch can occur on a different sample,
        # and even a within-trajectory peak ratio is not a transfer gain.
        trajectory = {k: v.amax(1) for k, v in amplitudes.items()}
        for key, (b, t) in indices.items():
            data = {"sample": b, "t": t, "gamma": gamma[b, t, n],
                    "projection": projection[b, t, n], "input_norm": h_norm[b, t],
                    "ftle": ftle[b, n], "gap": metrics["gap"][b, n]}
            for field in ("kappa", "J", "A_norm", "log_sigma_max"):
                data[field] = metrics[field][b, t, n]
            for name, value in amplitudes.items():
                data[name] = value[b, t, n]
                data[name + "_max_trajectory"] = trajectory[name][b, n]
            for row, site in zip(rows, _rows(data)):
                site["sample"], site["t"] = int(site["sample"]), int(site["t"])
                row[key] = site
        return rows


@torch.no_grad()
def layer_update_stats(raw, before_state_dict):
    """Measure actual parameter changes from a cloned pre-update state dict.

    L1, L2, ... and other partition the unique parameters (including tied
    embeddings only once). L*.cl_* entries are subsets of the layer totals.
    """
    groups = defaultdict(list)
    for name, parameter in raw.named_parameters():
        old = before_state_dict[name]
        norms = torch.stack([torch.linalg.vector_norm(t, dtype=torch.float64)
                             for t in (old, parameter - old)])
        parts = name.split(".")
        group = f"L{int(parts[1]) + 1}" if parts[0] == "layers" else "other"
        groups[group].append(norms)
        if len(parts) >= 5 and parts[2] == "mixer" and parts[3].startswith("cl_"):
            groups[f"{group}.{parts[3]}"].append(norms)

    totals = torch.stack([torch.stack(rows).norm(dim=0) for rows in groups.values()]).tolist()
    return {key: dict(before_norm=base, delta_norm=delta, relative_update=delta / base if base else None)
            for key, (base, delta) in zip(groups, totals)}
