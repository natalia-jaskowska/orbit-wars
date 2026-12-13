"""Batched on-device featurization straight from :class:`orbit_wars.sim.BatchState`.

Builds the five relative feature groups consumed by :class:`OrbitNet`:
  1. Global features ``(B, 26)``
  2. Planet features ``(B, N, 8)``
  3. Future planet threat curves ``(B, N, 32, 10)``
  4. Source-target future geometry ``(B, N, N, 32, 3)``
  5. Fleet-size candidate grid ``(B, N, N, 64, 5)``

Runs identically on GPU (CUDA reach kernel for training/evaluation) and CPU
(bit-exact Numba CPU reach port for Kaggle deployment).
"""

from __future__ import annotations

import copy
import math

import torch

from orbit_wars.sim import geometry as geo
from orbit_wars.sim.config import BOARD_SIZE, CENTER, SUN_RADIUS
from orbit_wars.sim.reach import (
    FLIGHT_CAP,
    _build_cuda_kernel,
    reach_grid_cpu,
    reach_horizon_1ship,
)
from orbit_wars.sim.state import BatchState

from .constants import (
    COMET_SPAWN_STEPS,
    GARRISON_LOG_NORM,
    N_RL,
    N_SIZE_BUCKETS,
    N_TIME_BUCKETS,
    NON_COMET_TTL,
    SIZE_LOG_NORM,
    TIME_BUCKETS,
    TIME_LOG_NORM,
)

_DIAG = 100.0 * math.sqrt(2.0)
_HORIZON = reach_horizon_1ship()

_PLANET_SLOT_FIELDS = (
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
)


def state_trajectory(state: BatchState, horizon: int = _HORIZON) -> dict:
    """Compute future planet/comet trajectories over ticks ``0..horizon`` on device."""
    dev = state.device
    B, P = state.p_alive.shape
    H1 = horizon + 1
    ks = torch.arange(H1, device=dev, dtype=torch.float64)

    rskip = (state.step == 0).to(torch.float64)
    px, py = state.p_x, state.p_y
    orbital_r = torch.hypot(px - CENTER, py - CENTER)
    theta0 = torch.atan2(py - CENTER, px - CENTER)
    rot_k = torch.clamp(ks[None, :] - rskip[:, None], min=0.0)
    ang = theta0[:, :, None] + state.angular_velocity[:, None, None] * rot_k[:, None, :]
    orb = state.p_is_orbiting[:, :, None]
    bx = torch.where(
        orb, CENTER + orbital_r[:, :, None] * torch.cos(ang), px[:, :, None].expand(B, P, H1)
    ).contiguous()
    by = torch.where(
        orb, CENTER + orbital_r[:, :, None] * torch.sin(ang), py[:, :, None].expand(B, P, H1)
    ).contiguous()
    present = torch.ones((B, P, H1), dtype=torch.bool, device=dev)

    comet = state.p_is_comet & state.p_alive
    if bool(comet.any()):
        cb, cj = comet.nonzero(as_tuple=True)
        grp = state.p_comet_grp[cb, cj]
        cpy = state.p_comet_copy[cb, cj]
        base = state.p_path_index[cb, cj]
        length = state.cg_len[cb, grp]
        paths = state.cg_paths[cb, grp, cpy]
        ksl = torch.arange(H1, device=dev, dtype=torch.int64)
        idxk = base[:, None] + ksl[None, :]
        cidx = torch.minimum(idxk.clamp(min=0), (length[:, None] - 1).clamp(min=0))
        bx[cb, cj] = torch.gather(paths[:, :, 0], 1, cidx)
        by[cb, cj] = torch.gather(paths[:, :, 1], 1, cidx)
        present[cb, cj] = idxk <= length[:, None]

    centers = torch.stack([bx[:, :, 0], by[:, :, 0]], dim=-1).contiguous()
    all_present = present.all(dim=2)
    last = torch.where(
        all_present,
        torch.full_like(all_present, H1, dtype=torch.int64),
        present.int().argmin(dim=2),
    )
    last = last.masked_fill(~state.p_alive, 0).contiguous()
    return {
        "bx": bx,
        "by": by,
        "centers": centers,
        "off": (state.p_radius + 0.1).contiguous(),
        "radius": state.p_radius.contiguous(),
        "garrison": state.p_ships.contiguous(),
        "last": last,
        "valid": state.p_alive,
    }


def bucket_sizes(garrison: torch.Tensor, k_buckets: int = N_SIZE_BUCKETS) -> torch.Tensor:
    """Candidate fleet sizes ``round((k + 1) / K * garrison)`` for buckets ``0..K-1``."""
    ks = torch.arange(1, k_buckets + 1, device=garrison.device, dtype=torch.float64)
    return torch.round(ks * garrison.clamp(min=1).unsqueeze(-1).double() / k_buckets)


def _reach_grid(traj: dict, cap: int = FLIGHT_CAP, nf: int = N_SIZE_BUCKETS) -> torch.Tensor:
    B, P = traj["valid"].shape
    dev = traj["valid"].device
    if dev.type != "cuda":
        return torch.from_numpy(reach_grid_cpu(traj, cap=cap, nf=nf)).to(dev)
    from numba import cuda

    res = torch.empty((B, P, P, nf), device=dev, dtype=torch.int16)
    kernel = _build_cuda_kernel()
    total = B * P * P * nf
    last = torch.minimum(traj["last"], torch.full_like(traj["last"], cap + 1)).contiguous()
    kernel[(total + 127) // 128, 128](
        cuda.as_cuda_array(traj["centers"]),
        cuda.as_cuda_array(traj["off"]),
        cuda.as_cuda_array(traj["bx"]),
        cuda.as_cuda_array(traj["by"]),
        cuda.as_cuda_array(traj["radius"]),
        cuda.as_cuda_array(traj["garrison"]),
        cuda.as_cuda_array(last),
        cuda.as_cuda_array(traj["valid"]),
        cap,
        nf,
        cuda.as_cuda_array(res),
    )
    return res


def _swept_t(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
    d0x = ax - p0x
    d0y = ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    static = a < 1e-12
    disc = b * b - 4.0 * a * c
    sq = torch.sqrt(disc.clamp(min=0.0))
    denom = torch.where(static, torch.ones_like(a), 2.0 * a)
    moving = (disc >= 0.0) & ((-b + sq) / denom >= 0.0) & ((-b - sq) / denom <= 1.0)
    return torch.where(static, c <= 0.0, moving)


def _point_seg_t(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    zero = l2 == 0.0
    tt = ((px - ax) * vx + (py - ay) * vy) / torch.where(zero, torch.ones_like(l2), l2)
    tt = torch.where(zero, torch.zeros_like(tt), tt).clamp(0.0, 1.0)
    dx = px - (ax + tt * vx)
    dy = py - (ay + tt * vy)
    return torch.sqrt(dx * dx + dy * dy)


@torch.no_grad()
def _incoming_curve(
    state: BatchState, traj: dict, cap: int = FLIGHT_CAP, *, return_landings: bool = False
):
    """Predict cumulative net incoming ships per planet over ticks ``0..cap``."""
    dev = state.device
    B, P = traj["valid"].shape
    H1 = cap + 1
    net = torch.zeros((B, P, H1), dtype=torch.int64, device=dev)
    nz = state.f_alive.nonzero(as_tuple=False)
    if nz.shape[0] == 0:
        if return_landings:
            return net, torch.full_like(state.f_ships, -1), torch.zeros_like(state.f_ships)
        return net
    fb, ff = nz[:, 0], nz[:, 1]
    speed = geo.fleet_speed(state.f_ships[fb, ff].clamp(min=1))
    ks = torch.arange(H1, device=dev, dtype=torch.float64)
    px = state.f_x[fb, ff, None] + ks[None, :] * (torch.cos(state.f_angle[fb, ff]) * speed)[:, None]
    py = state.f_y[fb, ff, None] + ks[None, :] * (torch.sin(state.f_angle[fb, ff]) * speed)[:, None]

    out = (px[:, 1:] < 0.0) | (px[:, 1:] > BOARD_SIZE) | (py[:, 1:] < 0.0) | (py[:, 1:] > BOARD_SIZE)
    sun = _point_seg_t(CENTER, CENTER, px[:, :-1], py[:, :-1], px[:, 1:], py[:, 1:]) < SUN_RADIUS
    kt = torch.arange(1, H1, device=dev)
    big = torch.full((), P * H1 + 1, device=dev, dtype=torch.int64)
    kill = torch.where(out | sun, kt[None, :], big).amin(1)

    code = torch.empty(nz.shape[0], dtype=torch.int64, device=dev)
    chunk = 4096
    for c0 in range(0, nz.shape[0], chunk):
        sl = slice(c0, c0 + chunk)
        cb = fb[sl]
        bx = traj["bx"][cb, :, :H1]
        by = traj["by"][cb, :, :H1]
        hit = _swept_t(
            px[sl, None, :-1],
            py[sl, None, :-1],
            px[sl, None, 1:],
            py[sl, None, 1:],
            bx[:, :, :-1],
            by[:, :, :-1],
            bx[:, :, 1:],
            by[:, :, 1:],
            traj["radius"][cb][:, :, None],
        )
        hit = (
            hit
            & traj["valid"][cb][:, :, None]
            & (kt[None, None, :] < traj["last"][cb][:, :, None])
            & (kt[None, None, :] <= kill[sl, None, None])
        )
        enc = kt[None, None, :] * P + torch.arange(P, device=dev)[None, :, None]
        code[sl] = torch.where(hit, enc, big).reshape(hit.shape[0], -1).amin(1)

    landed = code < P * H1 + 1
    tick_c = torch.where(landed, code // P, torch.zeros_like(code))
    tgt_c = torch.where(landed, code % P, torch.full_like(code, -1))
    tgt = torch.full_like(state.f_ships, -1)
    tick = torch.zeros_like(state.f_ships)
    tgt[fb, ff] = tgt_c
    tick[fb, ff] = tick_c

    town = state.p_owner[:, :P].gather(1, tgt.clamp(min=0))
    sgn = torch.where(state.f_owner == town, state.f_ships, -state.f_ships)
    sgn = torch.where(tgt >= 0, sgn, torch.zeros_like(sgn))
    net.view(B, P * H1).scatter_add_(1, tgt.clamp(min=0) * H1 + tick, sgn)
    cum = net.cumsum(-1)
    if return_landings:
        return cum, tgt, tick
    return cum


def _slot_order(state: BatchState, players: torch.Tensor):
    """Order players per lane as ``[me, strongest_opp, 2nd_opp, 3rd_opp]``."""
    dev = state.device
    B = state.B
    pl = torch.arange(4, device=dev)
    p_own = state.p_alive[:, :, None] & (state.p_owner[:, :, None] == pl[None, None, :])
    f_own = state.f_alive[:, :, None] & (state.f_owner[:, :, None] == pl[None, None, :])
    ship_total = (
        torch.where(p_own, state.p_ships[:, :, None], 0).sum(1)
        + torch.where(f_own, state.f_ships[:, :, None], 0).sum(1)
    ).double()
    is_me = pl[None, :] == players[:, None]
    key = torch.where(is_me, torch.full_like(ship_total, float("inf")), ship_total)
    order = torch.argsort(key, dim=1, descending=True)
    slot_of = torch.empty((B, 4), dtype=torch.int64, device=dev)
    slot_of.scatter_(1, order, torch.arange(4, device=dev)[None, :].expand(B, 4))
    return slot_of, order


def _context_features(state: BatchState, players: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Build global context features ``[B, 26]``."""
    dev = state.device
    B = state.B
    alive = state.p_alive
    pl = torch.arange(4, device=dev)
    p_own = alive[:, :, None] & (state.p_owner[:, :, None] == pl[None, None, :])
    f_own = state.f_alive[:, :, None] & (state.f_owner[:, :, None] == pl[None, None, :])
    garrison = torch.where(p_own, state.p_ships[:, :, None], 0).sum(1).double()
    fleet = torch.where(f_own, state.f_ships[:, :, None], 0).sum(1).double()
    production = torch.where(p_own, state.p_prod[:, :, None], 0).sum(1).double()
    pcount = p_own.sum(1).double()

    is_comet = state.p_is_comet & alive
    total_garrison = torch.where(alive, state.p_ships, 0).sum(1).double()
    total_fleet = torch.where(state.f_alive, state.f_ships, 0).sum(1).double()
    total_ships = total_garrison + total_fleet
    total_prod = torch.where(alive, state.p_prod, 0).sum(1).double()
    prod_excl_comet = torch.where(alive & ~state.p_is_comet, state.p_prod, 0).sum(1).double()
    n_excl_comet = (alive & ~state.p_is_comet).sum(1).double()
    n_planets = alive.sum(1).double()
    has_comet = is_comet.any(1).double()

    ship_tot4 = garrison + fleet
    exists = (pcount > 0) | (fleet > 0)
    me = players
    me_ships = ship_tot4.gather(1, me[:, None]).squeeze(1)
    n_other_alive = (exists & (pl[None, :] != me[:, None])).sum(1).double()
    place = ((pl[None, :] != me[:, None]) & (ship_tot4 > me_ships[:, None])).sum(1).double()

    def share(x, denom):
        s = x / denom.clamp(min=1)[:, None]
        return s.gather(1, order)

    turn = state.step.double()
    nxt = torch.full((B,), 100.0, device=dev, dtype=torch.float64)
    for sp in reversed(COMET_SPAWN_STEPS):
        nxt = torch.where(turn < sp, torch.full_like(nxt, sp) - turn, nxt)

    g_sh = share(garrison, total_ships)
    f_sh = share(fleet, total_ships)
    pr_sh = share(production, total_prod)
    pc_sh = share(pcount, n_planets)
    feats = torch.stack(
        [
            (n_other_alive - 2) / 0.8,
            (turn - 250) / 145,
            place / 1.5 - 1,
            (torch.log1p(total_fleet) - 3) / 2,
            (torch.log1p(total_garrison) - 6) / 1.5,
            (torch.log1p(production.sum(1)) - 3.5) / 1.0,
            (torch.log1p(prod_excl_comet) - 4.4) / 0.6,
            (n_excl_comet - 30) / 6,
            2.0 * has_comet - 1,
            (nxt - 50) / 30,
        ],
        dim=1,
    )
    extra = torch.cat(
        [
            (g_sh - 0.20) / 0.20,
            (f_sh - 0.05) / 0.08,
            (pr_sh - 0.25) / 0.25,
            (pc_sh - 0.25) / 0.25,
        ],
        dim=1,
    )
    return torch.cat([feats, extra], dim=1).to(torch.float32)


def _entity_features(state: BatchState, players: torch.Tensor, slot_of: torch.Tensor) -> torch.Tensor:
    """Build per-planet features ``[B, N, 8]`` (dead slots zeroed)."""
    dev = state.device
    B, P = state.p_alive.shape
    alive = state.p_alive
    owner = state.p_owner
    valid_owner = (owner >= 0) & (owner < 4)
    col = slot_of.gather(1, owner.clamp(min=0, max=3))
    onehot = torch.zeros((B, P, 4), device=dev)
    onehot.scatter_(2, col.clamp(min=0)[:, :, None], 1.0)
    onehot = onehot * (valid_owner & alive)[:, :, None].float()

    sign = torch.where(owner == players[:, None], 1.0, -1.0)
    signed_garr = sign * torch.log1p(state.p_ships.clamp(min=0).double()) / 3.5
    prod = (state.p_prod.double() - 3) / 1.5

    ttl = torch.full((B, P), NON_COMET_TTL, device=dev, dtype=torch.float64)
    comet = state.p_is_comet & alive
    if bool(comet.any()):
        cb, cj = comet.nonzero(as_tuple=True)
        rem = (state.cg_len[cb, state.p_comet_grp[cb, cj]] - state.p_path_index[cb, cj]).clamp(
            min=0
        )
        ttl[cb, cj] = rem.double()
    log_ttl = (torch.log1p(ttl) - 6.9) / 2.0
    is_comet = 2.0 * comet.float() - 1.0

    feats = torch.cat(
        [
            onehot,
            signed_garr[:, :, None].float(),
            prod[:, :, None].float(),
            log_ttl[:, :, None].float(),
            is_comet[:, :, None],
        ],
        dim=2,
    )
    return feats * alive[:, :, None].float()


_TIME_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _time_bucket_tensors(dev: torch.device, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (dev, horizon)
    if key not in _TIME_CACHE:
        val = torch.tensor(TIME_BUCKETS, device=dev, dtype=torch.float64)
        idx = torch.tensor(TIME_BUCKETS, device=dev, dtype=torch.int64).clamp(max=horizon)
        _TIME_CACHE[key] = (idx, val)
    return _TIME_CACHE[key]


def _geometry_time(traj: dict, bt_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bx, by = traj["bx"], traj["by"]
    sx, sy = bx[:, :, 0], by[:, :, 0]
    tx = bx[:, :, bt_idx].permute(0, 2, 1)
    ty = by[:, :, bt_idx].permute(0, 2, 1)
    vx = tx[:, :, None, :] - sx[:, None, :, None]
    vy = ty[:, :, None, :] - sy[:, None, :, None]
    dist = 2.0 * torch.hypot(vx, vy) / _DIAG - 1.0
    wx = (CENTER - sx)[:, None, :, None]
    wy = (CENTER - sy)[:, None, :, None]
    l2 = vx * vx + vy * vy
    tp = torch.clamp(
        torch.where(
            l2 > 0,
            (wx * vx + wy * vy) / torch.where(l2 > 0, l2, torch.ones_like(l2)),
            torch.zeros_like(l2),
        ),
        0.0,
        1.0,
    )
    d_sun = (torch.hypot(wx - tp * vx, wy - tp * vy) - SUN_RADIUS) / 20.0
    return (
        dist.permute(0, 2, 3, 1).to(torch.float32),
        d_sun.permute(0, 2, 3, 1).to(torch.float32),
    )


@torch.no_grad()
def _incoming_by_owner(state: BatchState, traj: dict, cap: int = FLIGHT_CAP) -> torch.Tensor:
    dev = state.device
    B, P = traj["valid"].shape
    H1 = cap + 1
    _, tgt, tick = _incoming_curve(state, traj, cap=cap, return_landings=True)
    own = state.f_owner
    ok = (tgt >= 0) & (own >= 0) & (own < 4)
    vals = torch.where(ok, state.f_ships, torch.zeros_like(state.f_ships)).to(torch.int64)
    idx = (tgt.clamp(min=0) * 4 + own.clamp(0, 3)) * H1 + tick.clamp(0, cap)
    hist = torch.zeros((B, P * 4 * H1), dtype=torch.int64, device=dev)
    hist.scatter_add_(1, idx, vals)
    return hist.view(B, P, 4, H1).cumsum(-1)


@torch.no_grad()
def _reachable_garrison(
    state: BatchState, arrival_full: torch.Tensor, cap: int = FLIGHT_CAP
) -> torch.Tensor:
    dev = state.device
    B, Ps, Pt = arrival_full.shape
    H1 = cap + 1
    reach = arrival_full > 0
    tick = arrival_full.clamp(0, cap)
    own = state.p_owner[:, :Ps]
    garr = state.p_ships[:, :Ps].to(torch.int64)
    ok = reach & (own[:, :, None] >= 0) & (own[:, :, None] < 4)
    own_e = own[:, :, None].expand(B, Ps, Pt).clamp(0, 3)
    vals = torch.where(
        ok, garr[:, :, None].expand(B, Ps, Pt), torch.zeros((), dtype=torch.int64, device=dev)
    )
    t_ax = torch.arange(Pt, device=dev)[None, None, :].expand(B, Ps, Pt)
    idx = (t_ax * 4 + own_e) * H1 + tick
    hist = torch.zeros((B, Pt * 4 * H1), dtype=torch.int64, device=dev)
    hist.scatter_add_(1, idx.reshape(B, -1), vals.reshape(B, -1))
    return hist.view(B, Pt, 4, H1).cumsum(-1)


def _as_players(state: BatchState, players) -> torch.Tensor:
    dev = state.device
    if not torch.is_tensor(players):
        players = (
            torch.full((state.B,), int(players), dtype=torch.int64, device=dev)
            if isinstance(players, int)
            else torch.tensor(list(players), dtype=torch.int64, device=dev)
        )
    return players.to(device=dev, dtype=torch.int64)


def working_state(state: BatchState, n: int = N_RL) -> BatchState:
    """Shallow read-only view of ``state`` sliced to the first ``n`` planet slots."""
    if n >= state.p_alive.shape[1]:
        return state
    sw = copy.copy(state)
    for f in _PLANET_SLOT_FIELDS:
        setattr(sw, f, getattr(state, f)[:, :n])
    return sw


@torch.no_grad()
def featurize_shared(state: BatchState):
    """Compute player-independent features once per turn across all player slots."""
    state = working_state(state)
    dev = state.device
    traj = state_trajectory(state)
    B, P = state.p_alive.shape
    K = N_SIZE_BUCKETS
    arrival = _reach_grid(traj, nf=K).long()
    reachable = arrival > 0
    arr_enc = torch.where(
        reachable, 1.0 - arrival.float() / 50.0, torch.full((), -1.0, device=dev)
    ).to(torch.float32)

    alive = state.p_alive
    pair_ok = alive[:, :, None] & alive[:, None, :]

    g = state.p_ships.clamp(min=1)
    sizes = bucket_sizes(state.p_ships, K)
    ch0 = (torch.log1p(sizes.float()) / SIZE_LOG_NORM)[:, :, None, :].expand(B, P, P, K)
    ch3 = (sizes / g[:, :, None].double()).float()[:, :, None, :].expand(B, P, P, K)
    cum = _incoming_curve(state, traj)
    T = torch.arange(FLIGHT_CAP + 1, device=dev)
    defend = (
        state.p_ships[:, :, None]
        + state.p_prod[:, :, None] * T[None, None, :] * (state.p_owner >= 0).long()[:, :, None]
        + cum
    ).clamp(min=0)
    dva = defend[:, None, :, :].expand(B, P, P, -1).gather(-1, arrival.clamp(min=0))
    ch2 = torch.where(
        reachable, torch.log1p(dva.float()) / GARRISON_LOG_NORM, torch.zeros((), device=dev)
    )
    margin = sizes.float()[:, :, None, :].expand(B, P, P, K) - dva.float()
    ch4 = torch.where(
        reachable,
        torch.sign(margin) * torch.log1p(margin.abs()) / GARRISON_LOG_NORM,
        torch.zeros((), device=dev),
    )
    size_grid = torch.stack([ch0, arr_enc, ch2, ch3, ch4], -1) * pair_ok[:, :, :, None, None].float()

    bt_idx, bt_val = _time_bucket_tensors(dev, traj["bx"].shape[2] - 1)
    Kt = N_TIME_BUCKETS
    dist, sun = _geometry_time(traj, bt_idx)
    inc = _incoming_by_owner(state, traj)
    reach = _reachable_garrison(state, arrival[:, :, :, K - 1])
    bt_clip = bt_val.long().clamp(max=FLIGHT_CAP)
    inc = inc[:, :, :, bt_clip]
    reach = reach[:, :, :, bt_clip]
    defend_base = (
        state.p_ships[:, :, None].double()
        + state.p_prod[:, :, None].double()
        * bt_val[None, None, :]
        * (state.p_owner >= 0).double()[:, :, None]
    )
    time_log = (torch.log1p(bt_val) / TIME_LOG_NORM).to(torch.float32)
    edge_time_grid = (
        torch.stack([time_log[None, None, None, :].expand(B, P, P, Kt), dist, sun], dim=-1)
        * pair_ok[:, :, :, None, None].float()
    )
    timepack = {
        "edge_time_grid": edge_time_grid,
        "time": time_log,
        "inc": inc,
        "reach": reach,
        "defend_base": defend_base,
    }
    return timepack, size_grid, alive, traj


def _assemble_node_time_grid(state: BatchState, players: torch.Tensor, order: torch.Tensor, timepack: dict):
    B, Pt, _, Kt = timepack["inc"].shape
    go = order[:, None, :, None].expand(B, Pt, 4, Kt)
    inc = timepack["inc"].gather(2, go).to(torch.float32)
    reach = timepack["reach"].gather(2, go).to(torch.float32)
    my_inc = inc[:, :, 0, :]
    enemy_inc = inc[:, :, 1:, :].sum(2)
    owner = state.p_owner[:, :Pt]
    sgn = torch.where(owner == players[:, None], 1.0, -1.0)
    balance = sgn[:, :, None] * timepack["defend_base"].to(torch.float32) + my_inc - enemy_inc
    g = GARRISON_LOG_NORM
    inc_n = torch.log1p(inc.clamp(min=0)) / g
    reach_n = torch.log1p(reach.clamp(min=0)) / g
    bal_n = torch.sign(balance) * torch.log1p(balance.abs()) / g
    time_n = timepack["time"][None, None, :].expand(B, Pt, Kt)
    grid = torch.cat(
        [
            time_n[..., None],
            inc_n.permute(0, 1, 3, 2),
            bal_n[..., None],
            reach_n.permute(0, 1, 3, 2),
        ],
        dim=-1,
    )
    return grid * state.p_alive[:, :, None, None].float()


@torch.no_grad()
def featurize_player(state: BatchState, players, timepack: dict | None = None):
    """Build player-perspective features ``(context, entity, node_time_grid, edge_time_grid)``."""
    state = working_state(state)
    players = _as_players(state, players)
    slot_of, order = _slot_order(state, players)
    context = _context_features(state, players, order)
    entity = _entity_features(state, players, slot_of)
    if timepack is None:
        return context, entity
    node_time_grid = _assemble_node_time_grid(state, players, order, timepack)
    return context, entity, node_time_grid, timepack["edge_time_grid"]


@torch.no_grad()
def featurize_state(state: BatchState, players):
    """Full single-perspective featurization ``(context, entity, ntg, etg, size_grid, alive)``."""
    timepack, size_grid, alive, _ = featurize_shared(state)
    context, entity, ntg, etg = featurize_player(state, players, timepack)
    return context, entity, ntg, etg, size_grid, alive
