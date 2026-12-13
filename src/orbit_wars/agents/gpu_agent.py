"""GPU-batched agent interface and :class:`OrbitNetGPUAgent` for fast arena evaluation."""

from __future__ import annotations

from pathlib import Path

import torch

from orbit_wars.model import features as feat
from orbit_wars.model import policy
from orbit_wars.model.orbitnet import OrbitNet
from orbit_wars.sim.geometry import as_player_tensor
from orbit_wars.sim.state import BatchState
from orbit_wars.sim.step import Moves

from .cpu_agent import load_orbitnet


class BatchedAgent:
    """Base interface for GPU-native batched Orbit Wars agents."""

    def reset(self, mask: torch.Tensor | None = None) -> None:
        return None

    def bact(self, state: BatchState, players) -> Moves:
        raise NotImplementedError


class OrbitNetGPUAgent(BatchedAgent):
    """GPU-batched :class:`OrbitNet` agent for head-to-head evaluation and calibration sweeps."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        model: OrbitNet | None = None,
        device: str | torch.device = "cuda",
        count_bias: float = 0.0,
        size_bias: float = 0.0,
        sample: bool = False,
        temperature: float = 1.0,
        seed: int | None = None,
        precision: str = "bf16",
    ):
        self.device = torch.device(device)
        if model is None:
            if checkpoint is None:
                raise ValueError("Provide either `checkpoint` or an initialized `model`.")
            model = load_orbitnet(checkpoint, device=self.device)
        self.model = model.to(self.device).eval()
        self.count_bias = float(count_bias)
        self.size_bias = float(size_bias)
        self.sample = bool(sample)
        self.temperature = float(temperature)
        self.seed = seed
        self.precision = precision
        self._gen: torch.Generator | None = None
        self.reset()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None and self.sample and self.seed is not None:
            self._gen = torch.Generator(device=self.device).manual_seed(self.seed)

    @torch.no_grad()
    def bact(self, state: BatchState, players, shared=None) -> Moves:
        pvec = as_player_tensor(players, state.B, state.device)
        if shared is None:
            timepack, grid, alive, traj = feat.featurize_shared(state)
        else:
            timepack, grid, alive, traj = shared
        ctx, ent, ntg, etg = feat.featurize_player(state, pvec, timepack)
        use_amp = self.precision == "bf16" and state.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _val, edge_logit, edge_emb, _, count_logit = self.model(
                ctx, ent, ntg, etg, grid, alive
            )
        legal = policy.legal_edges(grid, state, pvec)
        samp = policy.sample_action(
            edge_logit.float(),
            edge_emb.float(),
            self.model.size_head,
            count_logit.float(),
            legal,
            state,
            grid,
            kmax=self.model.cfg.kmax,
            generator=self._gen,
            greedy=not self.sample,
            temperature=self.temperature,
            count_bias=self.count_bias,
            size_bias=self.size_bias,
        )
        return policy.decode_moves(state, pvec, samp["chosen"], samp["size"], grid, traj)
