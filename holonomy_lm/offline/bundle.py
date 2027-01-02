"""Read-only forward traces from a trusted Phase 2C pre-update bundle."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ..models import build_model
from ..triton_gauge_kernel import capture_v7_scan, is_triton_prefix_enabled
from ..v7_diagnostics import _restore_rng, _rng


class OfflineBundle:
    """Replay saved microbatches on one device, without DDP, data shards or an optimizer.

    Load only trusted local snapshots. Their NumPy/Python RNG state requires
    torch.load(weights_only=False). State is restored per rank, in microbatch order.
    """

    def __init__(self, folder: Path, device: torch.device):
        self.folder, self.device = Path(folder), torch.device(device)
        meta = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if (meta.get("scope") not in ("gamma", "feedback") or meta.get("mask") != "clean"
                or not isinstance(meta.get("step"), int) or meta["step"] < 1
                or not isinstance(meta.get("world_size"), int) or meta["world_size"] < 1):
            raise ValueError("Expected an unmasked Phase 2C manifest")
        # The optimizer's large moment tensors are never touched.
        ckpt = torch.load(self.folder / "pre_step.pt", map_location="cpu", mmap=True, weights_only=False)
        args = ckpt["args"]
        if (ckpt["step"] + 1 != meta["step"] or ckpt["world_size"] != meta["world_size"]
                or args["arch"] != "v7_closed_c" or args["v7_mask"] != "clean" or args.get("diag_replay")
                or args["v7_lr_scope"] != meta["scope"] or args["v7_lr_scale"] != meta["scale"]
                or args["run_id"] != meta["run_id"] or meta["step"] > args["steps"]
                or args["grad_checkpoint"] or args["compile"]):
            raise ValueError("Inconsistent Phase 2C training configuration or pre-update step")
        # Build on CPU. Random initialization must not advance the user's RNG.
        with torch.random.fork_rng(devices=[]):
            model = build_model(args["arch"], args["preset"], vocab_size=ckpt["config"]["vocab_size"],
                                n_think_steps=args["think_steps"])
        if model.cfg.to_dict() != ckpt["config"]:
            raise ValueError("Saved model config differs from the training preset")
        model.load_state_dict(ckpt["model"], strict=True)
        del ckpt
        layers = [i + 1 for i, layer in enumerate(model.layers)
                  if getattr(layer.mixer, "closed_loop_mode", None) == "closed_loop_c"]
        if not layers:
            raise ValueError("Missing V7-C feedback layers")
        self.info = dict(meta, layers=layers, blocks=model.layers[layers[0] - 1].mixer.cl_gamma_proj.out_features,
                         device=str(self.device), **{k: args[k] for k in
                                                    ("seed", "arch", "preset", "seq_len", "batch_size", "grad_accum")})
        self._ranks = [self._read_rank(rank, model.cfg.vocab_size) for rank in range(meta["world_size"])]
        cuda_states = {r["rng"]["cuda"] is not None for r in self._ranks}
        if len(cuda_states) != 1:
            raise ValueError("Inconsistent RNG devices across saved ranks")
        trained_cuda = cuda_states.pop()
        probe = torch.empty(1, 2, 1, 6, device=self.device)
        self.info.update(source_device="cuda" if trained_cuda else "cpu",
                         bf16=trained_cuda and args["bf16"], triton=is_triton_prefix_enabled(probe))
        self._model = model.to(self.device).requires_grad_(False).train()

    def _read_rank(self, rank, vocab_size):
        info = self.info
        data = torch.load(self.folder / f"rank_{rank:03d}.pt", map_location="cpu", weights_only=False)
        if (data["rank"] != rank or data["step"] != info["step"] or data["stage"] != info["stage"]
                or data["consumed_microbatches"] != (info["step"] - 1) * info["grad_accum"]
                or len(data["batches"]) != info["grad_accum"]
                or not {"cpu", "cuda", "numpy", "python"}.issubset(data["rng"])):
            raise ValueError(f"Inconsistent rank, step, microbatches or RNG for rank {rank}")
        for micro, (x, y) in enumerate(data["batches"]):
            # Phase 2C uses MemmapLMDataset with labels shifted inside the loss.
            if (x.shape != (info["batch_size"], info["seq_len"]) or x.dtype != torch.long
                    or y.dtype != torch.long or not torch.equal(x, y)
                    or x.min() < 0 or x.max() >= vocab_size):
                raise ValueError(f"Invalid LM window at rank {rank}, micro {micro}")
        return data

    @torch.no_grad()
    def _forward(self, x, state):
        traces = []
        device = self.device
        previous = _rng(device)
        precision = torch.get_float32_matmul_precision()
        try:
            # A CPU fallback cannot install a CUDA generator. Keep autocast
            # consistent with the recorded training device even on that path.
            _restore_rng(dict(state, cuda=state["cuda"] if device.type == "cuda" else None), device)
            if device.type == "cuda":
                torch.set_float32_matmul_precision("high")
            with capture_v7_scan(lambda event, data: traces.append(data)), torch.amp.autocast(
                device.type, enabled=self.info["bf16"], dtype=torch.bfloat16
            ):
                self._model(x.to(device))  # labels are only used after the scans
            return traces, _rng(device)
        finally:
            # Restore before each yield, including when the consumer stops early.
            _restore_rng(previous, device)
            if device.type == "cuda":
                torch.set_float32_matmul_precision(precision)

    def scans(self, ranks=None):
        """Yield (rank, micro, 1-based layer, FP32 scan) for each requested saved rank."""
        selected = list(range(len(self._ranks)) if ranks is None else ranks)
        if (not selected or len(set(selected)) != len(selected)
                or any(type(r) is not int or not 0 <= r < len(self._ranks) for r in selected)):
            raise ValueError("Expected distinct in-range saved ranks")
        for rank in selected:
            data = self._ranks[rank]
            state = data["rng"]
            for micro, (x, _) in enumerate(data["batches"]):
                traces, state = self._forward(x, state)
                if len(traces) != len(self.info["layers"]):
                    raise RuntimeError("Missing or extra closed-loop scan")
                for layer, tensors in zip(self.info["layers"], traces):
                    flags = torch.stack([v.isfinite().all() for v in tensors.values()])
                    if not flags.all():
                        bad = [name for name, ok in zip(tensors, flags.tolist()) if not ok]
                        raise FloatingPointError(f"Nonfinite scan at {rank=}, {micro=}, {layer=}: {bad}")
                    yield rank, micro, layer, tensors
