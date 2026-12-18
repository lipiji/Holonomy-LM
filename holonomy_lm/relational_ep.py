"""Foundational Theory Proof Modules:
1. HolonomySequenceMachine    : Pure Non-Abelian SO(k)^m Dyadic Gauge Scan (S_5 6 -> 128 proof)
2. HolonomyRelationalField    : Einstein Paradox Radar & Unified Deduction/Abduction/Induction
3. EquilibriumHolonomyNet     : 100% Local Zero-Backprop Symmetric Equilibrium Propagation
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lie_ops import (
    dyadic_gauge_scan,
    exp_so,
    params_to_skew,
    riemannian_step_so,
    riemannian_step_sphere,
    wilson_loop_curvature,
)


class HolonomySequenceMachine(nn.Module):
    def __init__(self, num_states: int, num_ops: int, k: int = 6, m: int = 8, init_temp: float = 4.0) -> None:
        super().__init__()
        self.num_states, self.num_ops, self.k, self.m = num_states, num_ops, k, m
        self.n_gen = k * (k - 1) // 2
        self.state_raw = nn.Parameter(torch.randn(num_states, m, k) * 0.5)
        self.op_raw = nn.Parameter(torch.randn(num_ops, m, self.n_gen) * 0.4)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    def get_state_fibers(self) -> torch.Tensor:
        return F.normalize(self.state_raw, dim=-1, eps=1e-8)

    def get_op_matrices(self) -> torch.Tensor:
        return exp_so(params_to_skew(self.op_raw, self.k))

    def forward(self, init_state: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
        state_table = self.get_state_fibers()
        op_table = self.get_op_matrices()
        psi_0 = state_table[init_state]
        U_prefix = dyadic_gauge_scan(op_table[ops])
        psi_t = torch.einsum("btmij,bmj->btmi", U_prefix, psi_0)
        temp = self.log_temp.exp().clamp(0.5, 40.0)
        return temp * torch.einsum("btmk,vmk->btv", psi_t, state_table) / math.sqrt(self.m)


class HolonomyRelationalField(nn.Module):
    def __init__(self, num_entities: int, num_rels: int, k: int = 4, m: int = 8) -> None:
        super().__init__()
        self.num_entities, self.num_rels, self.k, self.m = num_entities, num_rels, k, m
        self.n_gen = k * (k - 1) // 2
        self.entity_raw = nn.Parameter(torch.randn(num_entities, m, k) * 0.5)
        self.rel_raw = nn.Parameter(torch.randn(num_rels, m, self.n_gen) * 0.4)
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0)))

    def entities(self) -> torch.Tensor:
        return F.normalize(self.entity_raw, dim=-1, eps=1e-8)

    def relations(self) -> torch.Tensor:
        return exp_so(params_to_skew(self.rel_raw, self.k))

    def forward_logits(self, src: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        ent, R = self.entities(), self.relations()
        pred = torch.einsum("bmij,bmj->bmi", R[rel], ent[src])
        temp = self.log_temp.exp().clamp(0.5, 40.0)
        return temp * torch.einsum("bmk,vmk->bv", pred, ent) / math.sqrt(self.m)

    @torch.no_grad()
    def zero_shot_abduction_logits(self, dst: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        ent, R = self.entities(), self.relations()
        pred_src = torch.einsum("bmji,bmj->bmi", R[rel], ent[dst])
        temp = self.log_temp.exp().clamp(0.5, 40.0)
        return temp * torch.einsum("bmk,vmk->bv", pred_src, ent) / math.sqrt(self.m)

    @torch.no_grad()
    def induce_relation_test_time(
        self, src_examples: torch.Tensor, dst_examples: torch.Tensor, steps: int = 120, lr: float = 0.7
    ) -> torch.Tensor:
        ent = self.entities()
        staple = torch.einsum("nmi,nmj->mij", ent[dst_examples], ent[src_examples]) / max(len(src_examples), 1)
        U = torch.eye(self.k, device=ent.device, dtype=ent.dtype).unsqueeze(0).repeat(self.m, 1, 1)
        for _ in range(steps):
            U = riemannian_step_so(U, staple, lr)
        return U

    @torch.no_grad()
    def wilson_cycle_curvature(self, rel_cycle: list[tuple[int, int]]) -> float:
        R = self.relations()
        W = torch.eye(self.k, device=R.device, dtype=R.dtype).unsqueeze(0).repeat(self.m, 1, 1)
        for rel_id, direction in rel_cycle:
            U = R[rel_id] if direction > 0 else R[rel_id].transpose(-1, -2)
            W = U @ W
        return float(wilson_loop_curvature(W).item())


class EquilibriumHolonomyNet(nn.Module):
    def __init__(self, n_hidden: int = 3, k: int = 4, m: int = 3, n_prototypes: int = 4, beta_higgs: float = 0.25) -> None:
        super().__init__()
        self.n_nodes = 2 + n_hidden
        self.k, self.m, self.n_gen, self.beta_higgs = k, m, k * (k - 1) // 2, beta_higgs
        edges = []
        for h in range(1, 1 + n_hidden):
            edges.append((0, h))
            edges.append((h, self.n_nodes - 1))
        for i in range(1, 1 + n_hidden):
            for j in range(i + 1, 1 + n_hidden):
                edges.append((i, j))
        self.edges = edges
        self.edge_omega = nn.Parameter(torch.randn(len(edges), m, self.n_gen) * 0.35)
        self.edge_w = nn.Parameter(torch.ones(len(edges)) * 0.8)
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, m, k) * 0.5)

    def link_matrices(self) -> torch.Tensor:
        return exp_so(params_to_skew(self.edge_omega, self.k))

    def internal_energy(self, psi: torch.Tensor) -> torch.Tensor:
        U = self.link_matrices()
        w = F.softplus(self.edge_w)
        e_matter = psi.new_zeros(psi.shape[0])
        for e_idx, (u, v) in enumerate(self.edges):
            diff = psi[:, v] - torch.einsum("mij,bmj->bmi", U[e_idx], psi[:, u])
            e_matter = e_matter + 0.5 * w[e_idx] * (diff * diff).sum(dim=(-1, -2))
        proto = F.normalize(self.prototypes, dim=-1, eps=1e-8)
        dots = torch.einsum("bnmk,pmk->bnmp", psi[:, 1:], proto)
        e_higgs = -(self.beta_higgs / 2.0) * torch.logsumexp(2.0 * dots, dim=-1).sum(dim=(-1, -2))
        return e_matter + e_higgs

    def task_loss(self, psi_out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = psi_out - target
        return 0.5 * (diff * diff).sum(dim=(-1, -2))

    def relax(self, psi_in, target=None, nudge=0.0, steps=100, lr=0.15, init_psi=None, create_graph=False):
        B = psi_in.shape[0]
        if init_psi is None:
            psi = torch.zeros(B, self.n_nodes, self.m, self.k, device=psi_in.device, dtype=psi_in.dtype)
            psi[:, 0] = psi_in
            psi[:, 1:, :, 0] = 1.0
        else:
            psi = init_psi.clone()
            psi[:, 0] = psi_in
        U = self.link_matrices()
        w = F.softplus(self.edge_w)
        proto = F.normalize(self.prototypes, dim=-1, eps=1e-8)
        for _ in range(steps):
            if not create_graph:
                psi = psi.detach()
            force = torch.zeros_like(psi)
            for e_idx, (u, v) in enumerate(self.edges):
                we, Ue = w[e_idx], U[e_idx]
                if v > 0:
                    force[:, v] = force[:, v] + we * torch.einsum("mij,bmj->bmi", Ue, psi[:, u])
                if u > 0:
                    force[:, u] = force[:, u] + we * torch.einsum("mji,bmj->bmi", Ue, psi[:, v])
            weights_p = F.softmax(2.0 * torch.einsum("bnmk,pmk->bnmp", psi[:, 1:], proto), dim=-1)
            force[:, 1:] = force[:, 1:] + self.beta_higgs * torch.einsum("bnmp,pmk->bnmk", weights_p, proto)
            if target is not None and nudge != 0.0:
                force[:, -1] = force[:, -1] + nudge * target
            psi = torch.cat([psi_in.unsqueeze(1), riemannian_step_sphere(psi[:, 1:], force[:, 1:], lr)], dim=1)
        return psi

    def ep_gradients(self, psi_in, target, delta=0.02, free_steps=120, nudge_steps=60, lr=0.15):
        with torch.no_grad():
            psi_free = self.relax(psi_in, steps=free_steps, lr=lr)
            loss_val = self.task_loss(psi_free[:, -1], target).mean().item()
            psi_pos = self.relax(psi_in, target=target, nudge=+delta, steps=nudge_steps, lr=lr, init_psi=psi_free)
            psi_neg = self.relax(psi_in, target=target, nudge=-delta, steps=nudge_steps, lr=lr, init_psi=psi_free)
        params = list(self.parameters())
        g_pos = torch.autograd.grad(self.internal_energy(psi_pos.detach()).mean(), params)
        g_neg = torch.autograd.grad(self.internal_energy(psi_neg.detach()).mean(), params)
        return [(gp - gn) / (2.0 * delta) for gp, gn in zip(g_pos, g_neg)], loss_val
