"""Batched game state for the GPU Orbit Wars simulator.

A single :class:`BatchState` holds ``B`` independent games as padded tensors
(planets in ``P_MAX`` slots, fleets in a growable number of slots) with
``alive`` masks. All geometry is ``float64`` to match the reference engine's
collision boundaries; integer quantities are ``int64``.

Planets are stored in engine-id-ascending order so the engine's "first swept
hit wins" tie-break reduces to the lowest occupied slot index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .config import EMPTY_OWNER, P_MAX, GameConfig


@dataclass
class BatchState:
    """``B`` Orbit Wars games represented as batched tensors on ``device``."""

    cfg: GameConfig
    device: torch.device

    # --- Per-env globals ---
    step: torch.Tensor
    angular_velocity: torch.Tensor
    done: torch.Tensor
    reward: torch.Tensor
    next_fleet_id: torch.Tensor
    fleet_overflow: torch.Tensor

    # --- Planets (P_MAX slots) ---
    p_alive: torch.Tensor
    p_id: torch.Tensor
    p_owner: torch.Tensor
    p_x: torch.Tensor
    p_y: torch.Tensor
    p_radius: torch.Tensor
    p_ships: torch.Tensor
    p_prod: torch.Tensor
    p_is_comet: torch.Tensor
    p_init_x: torch.Tensor
    p_init_y: torch.Tensor
    p_is_orbiting: torch.Tensor
    p_path_index: torch.Tensor
    p_comet_grp: torch.Tensor
    p_comet_copy: torch.Tensor

    # --- Fleets (growable slots; starts at cfg.f_max_init) ---
    f_alive: torch.Tensor
    f_id: torch.Tensor
    f_owner: torch.Tensor
    f_x: torch.Tensor
    f_y: torch.Tensor
    f_angle: torch.Tensor
    f_from: torch.Tensor
    f_ships: torch.Tensor

    # --- Precomputed comet schedule (up to 5 groups x 4 copies x Lmax) ---
    n_orig: torch.Tensor
    cg_n: torch.Tensor
    cg_spawn: torch.Tensor
    cg_ships: torch.Tensor
    cg_len: torch.Tensor
    cg_spawned: torch.Tensor
    cg_paths: torch.Tensor

    comet_schedule: list[list[dict[str, Any]]]

    @property
    def B(self) -> int:
        return self.step.shape[0]

    @property
    def n_players(self) -> int:
        return self.cfg.n_players

    @staticmethod
    def empty(B: int, cfg: GameConfig, device: torch.device, lmax: int = 1) -> BatchState:
        """Allocate a zeroed state with all slots empty/dead."""
        fm = cfg.f_max_init

        def f64(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64, device=device)

        def i64(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.int64, device=device)

        def bl(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bool, device=device)

        return BatchState(
            cfg=cfg,
            device=device,
            step=i64(B),
            angular_velocity=f64(B),
            done=bl(B),
            reward=f64(B, cfg.n_players),
            next_fleet_id=i64(B),
            fleet_overflow=bl(B),
            p_alive=bl(B, P_MAX),
            p_id=i64(B, P_MAX),
            p_owner=torch.full((B, P_MAX), EMPTY_OWNER, dtype=torch.int64, device=device),
            p_x=f64(B, P_MAX),
            p_y=f64(B, P_MAX),
            p_radius=f64(B, P_MAX),
            p_ships=i64(B, P_MAX),
            p_prod=i64(B, P_MAX),
            p_is_comet=bl(B, P_MAX),
            p_init_x=f64(B, P_MAX),
            p_init_y=f64(B, P_MAX),
            p_is_orbiting=bl(B, P_MAX),
            p_path_index=torch.full((B, P_MAX), -1, dtype=torch.int64, device=device),
            p_comet_grp=i64(B, P_MAX),
            p_comet_copy=i64(B, P_MAX),
            f_alive=bl(B, fm),
            f_id=i64(B, fm),
            f_owner=torch.full((B, fm), EMPTY_OWNER, dtype=torch.int64, device=device),
            f_x=f64(B, fm),
            f_y=f64(B, fm),
            f_angle=f64(B, fm),
            f_from=i64(B, fm),
            f_ships=i64(B, fm),
            n_orig=i64(B),
            cg_n=i64(B),
            cg_spawn=torch.full((B, 5), -1, dtype=torch.int64, device=device),
            cg_ships=i64(B, 5),
            cg_len=i64(B, 5),
            cg_spawned=bl(B, 5),
            cg_paths=f64(B, 5, 4, lmax, 2),
            comet_schedule=[[] for _ in range(B)],
        )

    def scores(self) -> torch.Tensor:
        """Live total ships per player as an int64 ``[B, n_players]`` tensor."""
        pl = torch.arange(self.n_players, device=self.device)
        p_own = self.p_alive[:, :, None] & (self.p_owner[:, :, None] == pl[None, None, :])
        f_own = self.f_alive[:, :, None] & (self.f_owner[:, :, None] == pl[None, None, :])
        zeros_p = torch.zeros_like(self.p_ships[:, :, None])
        zeros_f = torch.zeros_like(self.f_ships[:, :, None])
        ps = torch.where(p_own, self.p_ships[:, :, None], zeros_p).sum(dim=1)
        fs = torch.where(f_own, self.f_ships[:, :, None], zeros_f).sum(dim=1)
        return ps + fs

    def to_obs(self, b: int, player: int = 0) -> dict[str, Any]:
        """Convert lane ``b`` into an engine-compatible observation dict on CPU."""
        am = self.p_alive[b].cpu().numpy()
        idx = am.nonzero()[0]
        planets = [
            [
                int(self.p_id[b, j]),
                int(self.p_owner[b, j]),
                float(self.p_x[b, j]),
                float(self.p_y[b, j]),
                float(self.p_radius[b, j]),
                int(self.p_ships[b, j]),
                int(self.p_prod[b, j]),
            ]
            for j in idx
        ]
        fam = self.f_alive[b].cpu().numpy()
        fleets = [
            [
                int(self.f_id[b, j]),
                int(self.f_owner[b, j]),
                float(self.f_x[b, j]),
                float(self.f_y[b, j]),
                float(self.f_angle[b, j]),
                int(self.f_from[b, j]),
                int(self.f_ships[b, j]),
            ]
            for j in fam.nonzero()[0]
        ]
        comet_flags = self.p_is_comet[b].cpu().numpy()[idx]
        comet_pids = [p[0] for p, is_c in zip(planets, comet_flags, strict=True) if is_c]
        return {
            "player": player,
            "step": int(self.step[b]),
            "planets": planets,
            "fleets": fleets,
            "angular_velocity": float(self.angular_velocity[b]),
            "next_fleet_id": int(self.next_fleet_id[b]),
            "comets": [],
            "comet_planet_ids": comet_pids,
        }
