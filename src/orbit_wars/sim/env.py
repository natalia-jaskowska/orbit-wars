"""Batched Orbit Wars environments: rolling auto-reset ``BEnv`` and exact parity wrapper."""

from __future__ import annotations

import torch

from .config import (
    DEFAULT_COMET_SPEED,
    DEFAULT_EPISODE_STEPS,
    DEFAULT_SHIP_SPEED,
    GameConfig,
)
from .generate import reset_batch
from .state import BatchState
from .step import Moves, step

_BOARD_FIELDS = (
    "angular_velocity",
    "n_orig",
    "p_alive",
    "p_id",
    "p_owner",
    "p_x",
    "p_y",
    "p_radius",
    "p_ships",
    "p_prod",
    "p_is_comet",
    "p_init_x",
    "p_init_y",
    "p_is_orbiting",
    "p_path_index",
    "p_comet_grp",
    "p_comet_copy",
    "cg_n",
    "cg_spawn",
    "cg_ships",
    "cg_len",
    "cg_paths",
)


class BEnv:
    """Gym-style batched Orbit Wars environment with in-memory rolling board auto-reset."""

    def __init__(
        self,
        batch_size: int,
        n_players: int = 2,
        device: str | torch.device = "cuda",
        init_batch_size: int = 16384,
        episode_steps: int = DEFAULT_EPISODE_STEPS,
        ship_speed: float = DEFAULT_SHIP_SPEED,
        comet_speed: float = DEFAULT_COMET_SPEED,
        seed: int = 0,
        track_final: bool = False,
    ):
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.cfg = GameConfig(n_players, episode_steps, ship_speed, comet_speed)
        self.init_batch_size = max(int(init_batch_size), self.B)
        self.track_final = bool(track_final)
        self._seed = int(seed)
        self._gen_lo = 0
        self._buf: BatchState | None = None
        self._cursor = 0
        self.st: BatchState | None = None

    def _refill(self) -> None:
        lo = self._seed + self._gen_lo
        self._buf = reset_batch(
            range(lo, lo + self.init_batch_size),
            self.cfg,
            self.device,
            kind="fast",
        )
        self._gen_lo += self.init_batch_size
        self._cursor = 0

    def _draw_into(self, st: BatchState, lanes: torch.Tensor) -> None:
        k = int(lanes.numel())
        if k == 0:
            return
        if self._buf is None or self._cursor + k > self.init_batch_size:
            self._refill()
        assert self._buf is not None
        idx = torch.arange(self._cursor, self._cursor + k, device=self.device)
        self._cursor += k
        for f in _BOARD_FIELDS:
            getattr(st, f)[lanes] = getattr(self._buf, f)[idx]
        st.step[lanes] = 0
        st.done[lanes] = False
        st.reward[lanes] = 0.0
        st.next_fleet_id[lanes] = 0
        st.cg_spawned[lanes] = False
        st.fleet_overflow[lanes] = False
        st.f_alive[lanes] = False

    def reset(self) -> BatchState:
        """Start ``batch_size`` fresh games and return the live :class:`BatchState`."""
        if self._buf is None:
            self._refill()
        assert self._buf is not None
        self.st = BatchState.empty(
            self.B, self.cfg, self.device, lmax=self._buf.cg_paths.shape[3]
        )
        self._draw_into(self.st, torch.arange(self.B, device=self.device))
        return self.st

    def step(self, moves: Moves):
        """Advance one turn and auto-reset finished lanes."""
        assert self.st is not None
        step(self.st, moves)
        reward = self.st.reward.clone()
        done = self.st.done.clone()
        finished = bool(done.any())
        final = self.st.scores() if (self.track_final and finished) else None
        final_step = self.st.step.clone() if (self.track_final and finished) else None
        if finished:
            self._draw_into(self.st, done.nonzero(as_tuple=True)[0])
        return self.st, reward, done, {"final": final, "final_step": final_step}


class BatchedOrbitWars:
    """Thin reset/step wrapper (no auto-reset) used for parity tests and deterministic runs."""

    def __init__(self, seeds, cfg: GameConfig, device="cuda", kind: str = "exact"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.st: BatchState = reset_batch(seeds, cfg, self.device, kind=kind)

    def step(self, mv: Moves) -> BatchState:
        return step(self.st, mv)

    @property
    def done(self) -> torch.Tensor:
        return self.st.done


def moves_from_engine(st: BatchState, actions_per_env) -> Moves:
    """Convert per-env engine action lists ``[[from_id, angle, ships], ...]`` into :class:`Moves`."""
    B = st.B
    device = st.device
    flat = []
    for b in range(B):
        am = st.p_alive[b].cpu().numpy()
        ids = st.p_id[b].cpu().numpy()
        id2slot = {int(ids[j]): j for j in am.nonzero()[0]}
        rows = []
        for player, moves in enumerate(actions_per_env[b]):
            if not moves:
                continue
            for mvi in moves:
                if len(mvi) != 3:
                    continue
                from_id, angle, ships = mvi
                slot = id2slot.get(int(from_id), -1)
                rows.append((slot, float(angle), int(ships), player))
        flat.append(rows)

    M = max((len(r) for r in flat), default=0)
    src = torch.full((B, M), -1, dtype=torch.int64)
    ang = torch.zeros((B, M), dtype=torch.float64)
    shp = torch.zeros((B, M), dtype=torch.int64)
    plr = torch.zeros((B, M), dtype=torch.int64)
    for b, rows in enumerate(flat):
        for k, (slot, a, s, p) in enumerate(rows):
            src[b, k] = slot
            ang[b, k] = a
            shp[b, k] = s
            plr[b, k] = p
    return Moves(src.to(device), ang.to(device), shp.to(device), plr.to(device))
