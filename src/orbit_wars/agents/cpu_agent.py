"""Single-game CPU deployment agent for Kaggle's Orbit Wars runtime."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from orbit_wars.model import features as feat
from orbit_wars.model import policy
from orbit_wars.model.orbitnet import OrbitNet, OrbitNetConfig
from orbit_wars.sim.config import EMPTY_OWNER, ROTATION_RADIUS_LIMIT, GameConfig
from orbit_wars.sim.state import BatchState


def build_state_from_obs(
    obs: dict,
    turn: int,
    n_players: int = 2,
    device: str | torch.device = "cpu",
) -> BatchState:
    """Reconstruct a ``B=1`` :class:`BatchState` from a Kaggle Orbit Wars observation dict."""
    dev = torch.device(device)
    planets = obs["planets"]
    fleets = obs.get("fleets", []) or []
    comet_ids = set(obs.get("comet_planet_ids", []) or [])
    comets = obs.get("comets", []) or []

    lmax = 1
    for grp in comets:
        for path in grp["paths"]:
            lmax = max(lmax, len(path))
    cfg = GameConfig(n_players=n_players)
    st = BatchState.empty(1, cfg, dev, lmax=lmax)
    st.step[0] = int(turn)
    st.angular_velocity[0] = float(obs.get("angular_velocity", 0.0))

    id2slot: dict[int, int] = {}
    for s, p in enumerate(planets):
        pid, owner, x, y, radius, ships, prod = p
        id2slot[int(pid)] = s
        st.p_alive[0, s] = True
        st.p_id[0, s] = int(pid)
        st.p_owner[0, s] = int(owner)
        st.p_x[0, s] = float(x)
        st.p_y[0, s] = float(y)
        st.p_radius[0, s] = float(radius)
        st.p_ships[0, s] = int(ships)
        st.p_prod[0, s] = int(prod)
        is_comet = int(pid) in comet_ids
        st.p_is_comet[0, s] = is_comet
        st.p_init_x[0, s] = float(x)
        st.p_init_y[0, s] = float(y)
        orbital_r = ((x - 50.0) ** 2 + (y - 50.0) ** 2) ** 0.5
        st.p_is_orbiting[0, s] = (not is_comet) and (orbital_r + radius < ROTATION_RADIUS_LIMIT)

    for gi, grp in enumerate(comets):
        base = int(grp["path_index"])
        for ci, (pid, path) in enumerate(zip(grp["planet_ids"], grp["paths"], strict=True)):
            s = id2slot.get(int(pid))
            if s is None:
                continue
            st.p_comet_grp[0, s] = gi
            st.p_comet_copy[0, s] = ci
            st.p_path_index[0, s] = base
            st.cg_len[0, gi] = len(path)
            for k, (px, py) in enumerate(path):
                st.cg_paths[0, gi, ci, k, 0] = float(px)
                st.cg_paths[0, gi, ci, k, 1] = float(py)

    nf = len(fleets)
    if nf:
        if nf > st.f_alive.shape[1]:
            pad = nf - st.f_alive.shape[1]
            for name in ("f_alive", "f_id", "f_owner", "f_x", "f_y", "f_angle", "f_from", "f_ships"):
                t = getattr(st, name)
                fill = EMPTY_OWNER if name == "f_owner" else 0
                setattr(
                    st, name, torch.cat([t, torch.full((1, pad), fill, dtype=t.dtype, device=dev)], 1)
                )
        for f, fl in enumerate(fleets):
            fid, owner, x, y, angle, frm, ships = fl
            st.f_alive[0, f] = True
            st.f_id[0, f] = int(fid)
            st.f_owner[0, f] = int(owner)
            st.f_x[0, f] = float(x)
            st.f_y[0, f] = float(y)
            st.f_angle[0, f] = float(angle)
            st.f_from[0, f] = int(frm)
            st.f_ships[0, f] = int(ships)
    return st


def load_orbitnet(checkpoint: str | Path, device: str | torch.device = "cpu") -> OrbitNet:
    """Load an :class:`OrbitNet` checkpoint saved by ``training.bc`` or ``training.ppo``."""
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = OrbitNetConfig.from_dict(ck["model_config"])
    model = OrbitNet(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


class OrbitNetCPUAgent:
    """Single-game CPU agent running :class:`OrbitNet` within Kaggle's 1s/turn budget."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        model: OrbitNet | None = None,
        n_players: int = 2,
        count_bias: float = 0.0,
        size_bias: float = 0.0,
        sample: bool = False,
        seed: int | None = None,
        profile: bool | None = None,
    ):
        if model is None:
            if checkpoint is None:
                raise ValueError("Provide either `checkpoint` or an initialized `model`.")
            model = load_orbitnet(checkpoint, device="cpu")
        self.model = model.eval()
        self.n_players = int(n_players)
        self.count_bias = float(count_bias)
        self.size_bias = float(size_bias)
        self.sample = bool(sample)
        self.seed = seed
        self.profile = bool(os.environ.get("ORBIT_PROFILE")) if profile is None else bool(profile)
        self.reset()

    def reset(self) -> None:
        self.turn = 0
        self._gen = None
        if self.sample and self.seed is not None:
            self._gen = torch.Generator(device="cpu").manual_seed(self.seed)

    @torch.no_grad()
    def act(self, obs: dict) -> list[list]:
        ts = [("t0", time.perf_counter())] if self.profile else None
        st = build_state_from_obs(obs, self.turn, self.n_players, device="cpu")
        self.turn += 1
        if ts is not None:
            ts.append(("build", time.perf_counter()))

        timepack, grid, alive, traj = feat.featurize_shared(st)
        if ts is not None:
            ts.append(("featS", time.perf_counter()))

        pvec = torch.full((1,), int(obs["player"]), dtype=torch.int64)
        ctx, ent, ntg, etg = feat.featurize_player(st, pvec, timepack)
        if ts is not None:
            ts.append(("featP", time.perf_counter()))

        _val, edge_logit, edge_emb, _, count_logit = self.model(ctx, ent, ntg, etg, grid, alive)
        if ts is not None:
            ts.append(("fwd", time.perf_counter()))

        legal = policy.legal_edges(grid, st, pvec)
        samp = policy.sample_action(
            edge_logit.float(),
            edge_emb.float(),
            self.model.size_head,
            count_logit.float(),
            legal,
            st,
            grid,
            kmax=self.model.cfg.kmax,
            generator=self._gen,
            greedy=not self.sample,
            count_bias=self.count_bias,
            size_bias=self.size_bias,
        )
        moves = policy.decode_moves(st, pvec, samp["chosen"], samp["size"], grid, traj)
        src = moves.src_slot[0].tolist()
        ang = moves.angle[0].tolist()
        shp = moves.ships[0].tolist()
        pid = st.p_id[0].tolist()
        out = [
            [int(pid[s]), float(a), int(sh)]
            for s, a, sh in zip(src, ang, shp, strict=True)
            if s >= 0 and sh > 0
        ]
        if ts is not None:
            ts.append(("decode", time.perf_counter()))
            parts = " ".join(
                f"{ts[i][0]}={(ts[i][1] - ts[i - 1][1]) * 1e3:.0f}" for i in range(1, len(ts))
            )
            total = (ts[-1][1] - ts[0][1]) * 1e3
            print(f"[OrbitNetCPUAgent] turn {self.turn} {parts} total={total:.0f}ms", flush=True)
        return out

    def __call__(self, obs: dict, *_args) -> list[list]:
        return self.act(obs)
