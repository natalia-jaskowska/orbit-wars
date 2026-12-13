"""Batched 7-phase Orbit Wars turn as dense float64 tensor operations.

Phase order mirrors the official ``kaggle_environments`` Orbit Wars interpreter:
  1. comet spawn
  2. fleet launches (validated in slot/player order)
  3. production
  4. end-of-tick planet positions (rotation + comet path advance)
  5. fleet movement + swept collision (lowest planet slot wins)
  6. commit planet movement + remove expired comets + remove dead fleets
  7. combat resolution + termination scoring
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import (
    BOARD_SIZE,
    CENTER,
    COMET_PRODUCTION,
    COMET_RADIUS,
    EMPTY_OWNER,
    NEUTRAL_OWNER,
    SPEED_EXP,
    SPEED_LOG_DENOM_SHIPS,
    SUN_RADIUS,
)
from .state import BatchState

_LN_DENOM = float(torch.log(torch.tensor(SPEED_LOG_DENOM_SHIPS, dtype=torch.float64)))


@dataclass
class Moves:
    """Per-turn launch orders padded to ``M`` slots per env (``src_slot == -1`` = empty)."""

    src_slot: torch.Tensor  # int64 [B, M]
    angle: torch.Tensor     # f64   [B, M]
    ships: torch.Tensor     # int64 [B, M]
    player: torch.Tensor    # int64 [B, M]

    @property
    def M(self) -> int:
        return self.src_slot.shape[1]


def _fleet_speed(ships: torch.Tensor, max_speed: float) -> torch.Tensor:
    """``speed = 1 + (maxSpeed - 1) * (ln(ships) / ln(1000)) ** 1.5``, capped."""
    sp = 1.0 + (max_speed - 1.0) * (torch.log(ships.double()) / _LN_DENOM) ** SPEED_EXP
    return sp.clamp(max=max_speed)


def _grow_fleets(st: BatchState, new_cap: int) -> None:
    """Grow fleet tensor capacity on demand so launches are never dropped."""
    B, F = st.f_alive.shape

    def grow(t: torch.Tensor, fill: int | bool = 0) -> torch.Tensor:
        new = t.new_full((B, new_cap), fill)
        new[:, :F] = t
        return new

    st.f_alive = grow(st.f_alive, False)
    st.f_id = grow(st.f_id)
    st.f_owner = grow(st.f_owner, EMPTY_OWNER)
    st.f_x = grow(st.f_x)
    st.f_y = grow(st.f_y)
    st.f_angle = grow(st.f_angle)
    st.f_from = grow(st.f_from)
    st.f_ships = grow(st.f_ships)


def _spawn_comets(st: BatchState) -> None:
    """Activate comet groups due at ``st.step == spawn_step - 1``."""
    groups = torch.arange(5, device=st.device)
    due_all = (
        (~st.cg_spawned)
        & (groups[None, :] < st.cg_n[:, None])
        & (st.cg_spawn - 1 == st.step[:, None])
    )
    if not bool(due_all.any()):
        return
    for g in range(5):
        due = due_all[:, g]
        if not bool(due.any()):
            continue
        bi = due.nonzero(as_tuple=True)[0]
        base = st.n_orig[bi]
        ships = st.cg_ships[bi, g]
        for copy in range(4):
            slot = base + copy
            st.p_alive[bi, slot] = True
            st.p_owner[bi, slot] = NEUTRAL_OWNER
            st.p_ships[bi, slot] = ships
            st.p_prod[bi, slot] = COMET_PRODUCTION
            st.p_radius[bi, slot] = COMET_RADIUS
            st.p_is_comet[bi, slot] = True
            st.p_is_orbiting[bi, slot] = False
            st.p_x[bi, slot] = -99.0
            st.p_y[bi, slot] = -99.0
            st.p_id[bi, slot] = base + copy
            st.p_path_index[bi, slot] = -1
            st.p_comet_grp[bi, slot] = g
            st.p_comet_copy[bi, slot] = copy
        st.cg_spawned[bi, g] = True


def _planet_paths(st: BatchState):
    """Compute end-of-tick planet positions, collidable masks, and expired comets."""
    dx = st.p_init_x - CENTER
    dy = st.p_init_y - CENTER
    r = torch.hypot(dx, dy)
    init_angle = torch.atan2(dy, dx)
    ang = init_angle + st.angular_velocity[:, None] * st.step[:, None].double()
    rx = CENTER + r * torch.cos(ang)
    ry = CENTER + r * torch.sin(ang)
    new_x = torch.where(st.p_is_orbiting, rx, st.p_x).clone()
    new_y = torch.where(st.p_is_orbiting, ry, st.p_y).clone()
    collidable = st.p_alive.clone()
    expired = torch.zeros_like(st.p_alive)

    comet = st.p_is_comet & st.p_alive
    if bool(comet.any()):
        bi, pj = comet.nonzero(as_tuple=True)
        grp = st.p_comet_grp[bi, pj]
        cpy = st.p_comet_copy[bi, pj]
        length = st.cg_len[bi, grp]
        new_idx = st.p_path_index[bi, pj] + 1
        exp = new_idx >= length
        cidx = torch.minimum(new_idx, (length - 1).clamp(min=0))
        pos = st.cg_paths[bi, grp, cpy, cidx]
        old_x = st.p_x[bi, pj]
        old_y = st.p_y[bi, pj]
        new_x[bi, pj] = torch.where(exp, old_x, pos[:, 0])
        new_y[bi, pj] = torch.where(exp, old_y, pos[:, 1])
        collidable[bi, pj] = old_x >= 0.0
        expired[bi, pj] = exp
        st.p_path_index[bi, pj] = new_idx
    return new_x, new_y, collidable, expired


def _apply_launches(st: BatchState, mv: Moves) -> None:
    """Validate launches, deduct garrisons, and spawn fleets in slot order (sync-free)."""
    B = st.B
    ar = torch.arange(B, device=st.device)
    z = torch.zeros(B, dtype=torch.int64, device=st.device)
    for m in range(mv.M):
        slot = mv.src_slot[:, m]
        s = slot.clamp(min=0)
        owner = st.p_owner[ar, s]
        alive = st.p_alive[ar, s]
        here = st.p_ships[ar, s]
        nships = mv.ships[:, m]
        ok = (slot >= 0) & alive & (owner == mv.player[:, m]) & (nships > 0) & (here >= nships)
        st.p_ships[ar, s] = here - torch.where(ok, nships, z)

        free = (~st.f_alive).int().argmax(dim=1)
        has_free = (~st.f_alive).any(dim=1)
        place = ok & has_free
        st.fleet_overflow = st.fleet_overflow | (ok & ~has_free)

        angle = mv.angle[:, m]
        off = st.p_radius[ar, s] + 0.1
        sx = st.p_x[ar, s] + torch.cos(angle) * off
        sy = st.p_y[ar, s] + torch.sin(angle) * off
        from_id = st.p_id[ar, s]

        st.f_alive[ar, free] = st.f_alive[ar, free] | place
        st.f_owner[ar, free] = torch.where(place, mv.player[:, m], st.f_owner[ar, free])
        st.f_x[ar, free] = torch.where(place, sx, st.f_x[ar, free])
        st.f_y[ar, free] = torch.where(place, sy, st.f_y[ar, free])
        st.f_angle[ar, free] = torch.where(place, angle, st.f_angle[ar, free])
        st.f_from[ar, free] = torch.where(place, from_id, st.f_from[ar, free])
        st.f_ships[ar, free] = torch.where(place, nships, st.f_ships[ar, free])
        st.f_id[ar, free] = torch.where(place, st.next_fleet_id, st.f_id[ar, free])
        st.next_fleet_id = st.next_fleet_id + place.long()


def _production(st: BatchState) -> None:
    """Owned planets (including comets) generate ``production`` ships."""
    owned = st.p_alive & (st.p_owner >= 0)
    st.p_ships = st.p_ships + torch.where(owned, st.p_prod, torch.zeros_like(st.p_prod))


def _swept_hit(fox, foy, fnx, fny, pox, poy, pnx, pny, r):
    """Vectorized swept point-vs-moving-disc collision test."""
    d0x = fox - pox
    d0y = foy - poy
    dvx = (fnx - fox) - (pnx - pox)
    dvy = (fny - foy) - (pny - poy)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    disc = b * b - 4.0 * a * c
    sq = torch.sqrt(disc.clamp(min=0.0))
    two_a = 2.0 * a
    t1 = (-b - sq) / two_a
    t2 = (-b + sq) / two_a
    hit_quad = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
    hit_lin = c <= 0.0
    return torch.where(a < 1e-12, hit_lin, hit_quad)


def _point_seg_dist_center(ox, oy, nx, ny):
    """Minimum distance from board center (the sun) to segment ``old -> new``."""
    wx = nx - ox
    wy = ny - oy
    l2 = wx * wx + wy * wy
    t = ((CENTER - ox) * wx + (CENTER - oy) * wy) / l2.clamp(min=1e-300)
    t = t.clamp(0.0, 1.0)
    t = torch.where(l2 == 0.0, torch.zeros_like(t), t)
    px = ox + t * wx
    py = oy + t * wy
    return torch.hypot(CENTER - px, CENTER - py)


def _move_and_collide(st: BatchState, pnx, pny, collidable, width: int) -> torch.Tensor:
    """Move live fleets within ``width``, resolve swept collisions, and accumulate combat ships."""
    B, P = st.p_x.shape
    dev = st.device
    np_ = st.n_players
    if width == 0:
        return torch.zeros((B, P, np_), dtype=torch.int64, device=dev)
    sl = slice(0, width)
    falive = st.f_alive[:, sl]

    speed = _fleet_speed(st.f_ships[:, sl].clamp(min=1), st.cfg.ship_speed)
    fox, foy = st.f_x[:, sl], st.f_y[:, sl]
    fnx = fox + torch.cos(st.f_angle[:, sl]) * speed
    fny = foy + torch.sin(st.f_angle[:, sl]) * speed

    hit = _swept_hit(
        fox[:, :, None],
        foy[:, :, None],
        fnx[:, :, None],
        fny[:, :, None],
        st.p_x[:, None, :],
        st.p_y[:, None, :],
        pnx[:, None, :],
        pny[:, None, :],
        st.p_radius[:, None, :],
    )
    hit = hit & collidable[:, None, :] & falive[:, :, None]

    any_hit = hit.any(dim=2)
    slot_idx = torch.arange(P, device=dev)[None, None, :].expand(B, width, P)
    first_slot = torch.where(hit, slot_idx, torch.full_like(slot_idx, P)).min(dim=2).values

    oob = (fnx < 0) | (fnx > BOARD_SIZE) | (fny < 0) | (fny > BOARD_SIZE)
    sun = _point_seg_dist_center(fox, foy, fnx, fny) < SUN_RADIUS
    removed = falive & (any_hit | oob | sun)

    # Commit after swept/sun checks because fox/foy alias st.f_x/st.f_y.
    st.f_x[:, sl] = fnx
    st.f_y[:, sl] = fny

    arr = falive & any_hit
    ps = torch.where(arr, first_slot, torch.zeros_like(first_slot))
    ow = st.f_owner[:, sl].clamp(min=0)
    sh = torch.where(arr, st.f_ships[:, sl], torch.zeros_like(st.f_ships[:, sl]))
    bidx = torch.arange(B, device=dev)[:, None].expand(B, width)
    flat = (bidx * P + ps) * np_ + ow
    combat = torch.zeros(B * P * np_, dtype=torch.int64, device=dev)
    combat.scatter_add_(0, flat.reshape(-1), sh.reshape(-1))
    combat = combat.view(B, P, np_)

    st.f_alive[:, sl] = falive & ~removed
    return combat


def _commit_planet_positions(st: BatchState, pnx, pny) -> None:
    st.p_x = torch.where(st.p_alive, pnx, st.p_x)
    st.p_y = torch.where(st.p_alive, pny, st.p_y)


def _combat(st: BatchState, combat: torch.Tensor) -> None:
    """Resolve queued multi-player combats on each planet."""
    present = combat > 0
    n_present = present.sum(dim=2)
    top1, top1_owner = combat.max(dim=2)
    masked = combat.scatter(2, top1_owner[:, :, None], -1)
    top2 = masked.max(dim=2).values.clamp(min=0)

    multi = n_present >= 2
    survivor = torch.where(multi, top1 - top2, top1)
    tie = multi & (top1 == top2)
    survivor = torch.where(tie, torch.zeros_like(survivor), survivor)
    survivor_owner = torch.where(
        survivor > 0, top1_owner, torch.full_like(top1_owner, NEUTRAL_OWNER)
    )

    act = st.p_alive & (n_present >= 1) & (survivor > 0)
    same = act & (st.p_owner == survivor_owner)
    st.p_ships = st.p_ships + torch.where(same, survivor, torch.zeros_like(survivor))
    atk = act & ~same
    new_ships = st.p_ships - survivor
    flipped = atk & (new_ships < 0)
    st.p_owner = torch.where(flipped, survivor_owner, st.p_owner)
    st.p_ships = torch.where(atk, torch.where(new_ships < 0, -new_ships, new_ships), st.p_ships)


def _terminate(st: BatchState) -> None:
    """Check termination and assign terminal rewards (+1 to tied max > 0, else -1)."""
    np_ = st.n_players
    pl = torch.arange(np_, device=st.device)
    own_planet = (st.p_alive[:, :, None] & (st.p_owner[:, :, None] == pl[None, None, :])).any(dim=1)
    own_fleet = (st.f_alive[:, :, None] & (st.f_owner[:, :, None] == pl[None, None, :])).any(dim=1)
    n_alive = (own_planet | own_fleet).sum(dim=1)

    step_term = st.step >= (st.cfg.episode_steps - 2)
    newly = (~st.done) & (step_term | (n_alive <= 1))

    p_ships_pl = torch.where(
        st.p_alive[:, :, None] & (st.p_owner[:, :, None] == pl[None, None, :]),
        st.p_ships[:, :, None],
        torch.zeros_like(st.p_ships[:, :, None]),
    ).sum(dim=1)
    f_ships_pl = torch.where(
        st.f_alive[:, :, None] & (st.f_owner[:, :, None] == pl[None, None, :]),
        st.f_ships[:, :, None],
        torch.zeros_like(st.f_ships[:, :, None]),
    ).sum(dim=1)
    scores = (p_ships_pl + f_ships_pl).double()
    max_score = scores.max(dim=1, keepdim=True).values
    win = (scores == max_score) & (max_score > 0)
    rew = torch.where(win, torch.ones_like(scores), torch.full_like(scores, -1.0))
    st.reward = torch.where(newly[:, None], rew, st.reward)
    st.done = st.done | newly


def step(st: BatchState, mv: Moves) -> BatchState:
    """Advance every game in ``st`` by one turn in place."""
    F = st.f_alive.shape[1]
    occ = st.f_alive.any(dim=0)
    footprint = int((occ * (torch.arange(F, device=st.device) + 1)).max().item())
    width = footprint + mv.M
    if width > F:
        _grow_fleets(st, 1 << (width - 1).bit_length())

    _spawn_comets(st)
    _apply_launches(st, mv)
    _production(st)
    pnx, pny, collidable, expired = _planet_paths(st)
    combat = _move_and_collide(st, pnx, pny, collidable, width)
    _commit_planet_positions(st, pnx, pny)
    st.p_alive = st.p_alive & ~expired
    st.p_is_comet = st.p_is_comet & ~expired
    _combat(st, combat)
    _terminate(st)
    st.step = st.step + 1
    return st
