"""Batched float64 kinematics and leading-intercept geometry on :class:`BatchState`."""

from __future__ import annotations

import math

import torch

from .config import (
    BOARD_SIZE,
    CENTER,
    DEFAULT_SHIP_SPEED,
    ROTATION_RADIUS_LIMIT,
    SPEED_EXP,
    SPEED_LOG_DENOM_SHIPS,
    SUN_RADIUS,
)
from .state import BatchState
from .step import Moves

MAX_SPEED = DEFAULT_SHIP_SPEED
_LN_DENOM = math.log(SPEED_LOG_DENOM_SHIPS)
_BOARD_DIAGONAL = BOARD_SIZE * math.sqrt(2.0)
HORIZON = max(1, min(500, int(math.ceil(_BOARD_DIAGONAL / 1.0)) + 2))
T = HORIZON + 1


def as_player_tensor(players, B: int, device) -> torch.Tensor:
    """Normalize scalar/list/tensor ``players`` to an int64 ``[B]`` tensor."""
    if torch.is_tensor(players):
        return players.to(device=device, dtype=torch.int64)
    if isinstance(players, int):
        return torch.full((B,), players, dtype=torch.int64, device=device)
    return torch.tensor(list(players), dtype=torch.int64, device=device)


def fleet_speed(ships: torch.Tensor) -> torch.Tensor:
    """``speed = 1 + (MAX_SPEED - 1) * (ln(ships) / ln(1000)) ** 1.5``, capped."""
    sp = 1.0 + (MAX_SPEED - 1.0) * (torch.log(ships.double()) / _LN_DENOM) ** SPEED_EXP
    return sp.clamp(max=MAX_SPEED)


def nearest_target(state: BatchState, pl: torch.Tensor):
    """For each planet slot, pick the nearest non-owned alive planet by current distance."""
    alive, owner = state.p_alive, state.p_owner
    px, py = state.p_x, state.p_y
    B, P = alive.shape
    owned = alive & (owner == pl[:, None])
    tgt_mask = alive & (owner != pl[:, None])
    has_target = tgt_mask.any(dim=1)

    dx = px[:, :, None] - px[:, None, :]
    dy = py[:, :, None] - py[:, None, :]
    dist = torch.hypot(dx, dy)
    inf = torch.full_like(dist, float("inf"))
    dist = torch.where(tgt_mask[:, None, :], dist, inf)

    minval = dist.min(dim=2, keepdim=True).values
    is_min = dist == minval
    slot_j = torch.arange(P, device=alive.device)[None, None, :].expand(B, P, P)
    big = torch.full_like(slot_j, P)
    tgt_slot = torch.where(is_min, slot_j, big).min(dim=2).values.clamp(max=P - 1)
    return tgt_slot, owned, has_target


def pack_moves(
    state: BatchState,
    pl: torch.Tensor,
    fire: torch.Tensor,
    angle: torch.Tensor,
    ships: torch.Tensor,
) -> Moves:
    """Compact per-slot launch masks into a padded :class:`Moves` in slot-ascending order."""
    B, P = fire.shape
    dev = state.device
    counts = fire.sum(dim=1)
    M = int(counts.max().item()) if B else 0
    src = torch.full((B, M), -1, dtype=torch.int64, device=dev)
    ang = torch.zeros((B, M), dtype=torch.float64, device=dev)
    shp = torch.zeros((B, M), dtype=torch.int64, device=dev)
    plr = pl[:, None].expand(B, M).contiguous()
    if M > 0:
        slot = torch.arange(P, device=dev)[None, :].expand(B, P)
        col = fire.long().cumsum(dim=1) - 1
        bidx = torch.arange(B, device=dev)[:, None].expand(B, P)[fire]
        c = col[fire]
        src[bidx, c] = slot[fire]
        ang[bidx, c] = angle[fire]
        shp[bidx, c] = ships[fire].to(torch.int64)
    return Moves(src, ang, shp, plr)


def _swept_roots(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    small = a < 1e-12
    disc = b * b - 4.0 * a * c
    ok = (~small) & (disc >= 0.0)
    sq = torch.sqrt(disc.clamp(min=0.0))
    denom = torch.where(small, torch.ones_like(a), 2.0 * a)
    t_lo = (-b - sq) / denom
    t_hi = (-b + sq) / denom
    hit = ok & (t_hi >= 0.0) & (t_lo <= 1.0)
    return torch.where(small, c <= 0.0, hit)


def _point_seg_dist_to_center(ax, ay, bx, by) -> torch.Tensor:
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    t = ((CENTER - ax) * vx + (CENTER - ay) * vy) / torch.where(l2 == 0.0, torch.ones_like(l2), l2)
    t = t.clamp(0.0, 1.0)
    dx = CENTER - (ax + t * vx)
    dy = CENTER - (ay + t * vy)
    return torch.hypot(dx, dy)


def target_trajectory(tpx, tpy, tr, omega, rot_skip):
    """Predict target positions ``(bx, by)`` ``[N, T]`` for orbiting/static planets."""
    dev = tpx.device
    ks = torch.arange(T, device=dev)[None, :]
    rot_k = (ks - rot_skip[:, None]).clamp(min=0).double()
    orbital_r = torch.hypot(tpx - CENTER, tpy - CENTER)
    base_ang = torch.atan2(tpy - CENTER, tpx - CENTER)
    ang = base_ang[:, None] + omega[:, None] * rot_k
    ox = CENTER + orbital_r[:, None] * torch.cos(ang)
    oy = CENTER + orbital_r[:, None] * torch.sin(ang)
    orbiting = (orbital_r + tr < ROTATION_RADIUS_LIMIT)[:, None]
    bx = torch.where(orbiting, ox, tpx[:, None].expand(-1, T))
    by = torch.where(orbiting, oy, tpy[:, None].expand(-1, T))
    return bx, by


def first_connect(sx, sy, off, v, r, bx, by, max_block_elems: int = 50_000_000):
    """Batched exact leading-intercept solver returning first connecting aim-turn ``k_star`` (or -1)."""
    N = sx.shape[0]
    dev = sx.device
    Tn = bx.shape[1]
    ks = torch.arange(Tn, device=dev, dtype=torch.float64)

    dxk = bx - sx[:, None]
    dyk = by - sy[:, None]
    dist = torch.hypot(dxk, dyk)
    reach = off[:, None] + ks[None, :] * v[:, None] + r[:, None]
    cond = (ks[None, :] >= 1.0) & (reach >= dist)
    idx_k = torch.arange(Tn, device=dev)[None, :]
    k_lb = torch.where(cond, idx_k, torch.full_like(idx_k, Tn)).min(dim=1).values
    valid_k = (idx_k >= k_lb[:, None]) & (dist >= 1e-9)

    bo_x, bo_y = bx[:, None, : Tn - 1], by[:, None, : Tn - 1]
    bn_x, bn_y = bx[:, None, 1:Tn], by[:, None, 1:Tn]
    tm1 = torch.arange(0, Tn - 1, device=dev, dtype=torch.float64)
    tt = torch.arange(1, Tn, device=dev, dtype=torch.float64)
    idx_t = torch.arange(Tn - 1, device=dev)
    a_old = (off[:, None] + tm1[None, :] * v[:, None])[:, None, :]
    a_new = (off[:, None] + tt[None, :] * v[:, None])[:, None, :]
    r2 = (r * r)[:, None, None]

    connects = torch.zeros((N, Tn), dtype=torch.bool, device=dev)
    block = max(1, min(Tn - 1, max_block_elems // max(N * (Tn - 1), 1))) if N else Tn - 1
    for k0 in range(1, Tn, block):
        kb = torch.arange(k0, min(k0 + block, Tn), device=dev)
        distb = dist[:, kb].clamp_min(1e-12)
        dirx = (dxk[:, kb] / distb)[:, :, None]
        diry = (dyk[:, kb] / distb)[:, :, None]
        fox = sx[:, None, None] + a_old * dirx
        foy = sy[:, None, None] + a_old * diry
        fnx = sx[:, None, None] + a_new * dirx
        fny = sy[:, None, None] + a_new * diry

        d0x = fox - bo_x
        d0y = foy - bo_y
        dvx = (fnx - fox) - (bn_x - bo_x)
        dvy = (fny - foy) - (bn_y - bo_y)
        hit = _swept_roots(
            dvx * dvx + dvy * dvy,
            2.0 * (d0x * dvx + d0y * dvy),
            d0x * d0x + d0y * d0y - r2,
        )
        leave = (fnx < 0.0) | (fnx > BOARD_SIZE) | (fny < 0.0) | (fny > BOARD_SIZE)
        sun = _point_seg_dist_to_center(fox, foy, fnx, fny) < SUN_RADIUS
        event = hit | leave | sun
        has_ev = event.any(dim=2)
        first = torch.where(event, idx_t, torch.full_like(idx_t, Tn - 2)).min(dim=2).values
        connects[:, kb] = hit.gather(2, first[:, :, None]).squeeze(2) & has_ev

    hit_k = connects & valid_k
    k_star = torch.where(hit_k, idx_k, torch.full_like(idx_k, Tn)).min(dim=1).values
    return torch.where(k_star < Tn, k_star, torch.full_like(k_star, -1))
