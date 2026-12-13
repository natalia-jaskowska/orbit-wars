"""Fast, GPU-vectorized board and comet-schedule generator (``kind='fast'``).

Follows the official Orbit Wars board/comet generation distribution via batched
rejection sampling on device while keeping step dynamics bit-exact.
"""

from __future__ import annotations

import math

import torch

from .config import (
    BOARD_SIZE,
    CENTER,
    COMET_RADIUS,
    COMET_SPAWN_STEPS,
    HOME_SHIPS,
    NEUTRAL_OWNER,
    P_MAX,
    PLANET_CLEARANCE,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
    GameConfig,
)
from .state import BatchState

_HALF_PI = math.pi / 2.0
_DENSE = 2048
_MAXW = 256
_PI = math.pi


def _gen_planets_fast(B: int, device: torch.device, gen: torch.Generator, K: int = 16):
    """Vectorized 4-fold symmetric planet placement with K candidates per iteration."""
    f64 = torch.float64
    dev = device

    def z(dt=f64) -> torch.Tensor:
        return torch.zeros(B, P_MAX, dtype=dt, device=dev)

    cx, cy, cr, corb = z(), z(), z(), z()
    cprod = z(torch.int64)
    cships = z(torch.int64)
    crot = z(torch.bool)
    calive = z(torch.bool)
    ngrp = torch.zeros(B, dtype=torch.int64, device=dev)
    nstat = torch.zeros(B, dtype=torch.int64, device=dev)
    norb = torch.zeros(B, dtype=torch.int64, device=dev)
    num_groups = torch.randint(5, 11, (B,), generator=gen, device=dev)
    ar = torch.arange(B, device=dev)

    def randprod():
        p = torch.randint(1, 6, (B, K), generator=gen, device=dev)
        return p, 1.0 + torch.log(p.double())

    def place_k(sx, sy, r, prod, ships, orbital_r, is_rot, want):
        cxk = torch.stack([sy, BOARD_SIZE - sx, sx, BOARD_SIZE - sy], dim=2)
        cyk = torch.stack([sx, sy, BOARD_SIZE - sy, BOARD_SIZE - sx], dim=2)
        dx = cxk[:, :, :, None] - cx[:, None, None, :]
        dy = cyk[:, :, :, None] - cy[:, None, None, :]
        clash = (
            torch.sqrt(dx * dx + dy * dy)
            < (r[:, :, None, None] + cr[:, None, None, :] + PLANET_CLEARANCE)
        ) & calive[:, None, None, :]
        cross = (
            (is_rot[:, :, None] != crot[:, None, :])
            & (
                torch.abs(orbital_r[:, :, None] - corb[:, None, :])
                < (r[:, :, None] + cr[:, None, :] + PLANET_CLEARANCE)
            )
            & calive[:, None, :]
        )
        bad = clash.any(dim=3).any(dim=2) | cross.any(dim=2)
        room = (ngrp * 4 + 4) <= P_MAX
        valid = want & ~bad & room[:, None]
        has = valid.any(dim=1)
        fv = valid.int().argmax(dim=1)

        def sel(t: torch.Tensor) -> torch.Tensor:
            return t[ar, fv]

        acc = has
        base = ngrp * 4
        slots = base[:, None] + torch.arange(4, device=dev)
        ai = ar[:, None].expand(B, 4)
        a4 = acc[:, None].expand(B, 4)

        def e4(v: torch.Tensor) -> torch.Tensor:
            return v[:, None].expand(B, 4)

        is_rot_sel = sel(is_rot)
        calive[ai, slots] = calive[ai, slots] | a4
        cx[ai, slots] = torch.where(a4, cxk[ar, fv], cx[ai, slots])
        cy[ai, slots] = torch.where(a4, cyk[ar, fv], cy[ai, slots])
        cr[ai, slots] = torch.where(a4, e4(sel(r)), cr[ai, slots])
        corb[ai, slots] = torch.where(a4, e4(sel(orbital_r)), corb[ai, slots])
        crot[ai, slots] = torch.where(a4, e4(is_rot_sel), crot[ai, slots])
        cprod[ai, slots] = torch.where(a4, e4(sel(prod)), cprod[ai, slots])
        cships[ai, slots] = torch.where(a4, e4(sel(ships)), cships[ai, slots])
        ngrp.add_(acc.long())
        nstat.add_((acc & ~is_rot_sel).long())
        norb.add_((acc & is_rot_sel).long())
        return acc

    def rand_k(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(B, K, generator=gen, device=dev, dtype=f64)

    no_rot = torch.zeros(B, K, dtype=torch.bool, device=dev)

    # Phase 1: >= 3 static groups
    for it in range(40):
        if it % 4 == 0 and bool((nstat >= 3).all()):
            break
        prod, r = randprod()
        angle = rand_k(0.0, _HALF_PI)
        min_orb = ROTATION_RADIUS_LIMIT - r
        denom = torch.maximum(torch.cos(angle), torch.sin(angle))
        max_orb = (BOARD_SIZE - CENTER - r) / denom
        orbital_r = min_orb + (max_orb - min_orb) * torch.rand(
            B, K, generator=gen, device=dev, dtype=f64
        )
        sx = CENTER + orbital_r * torch.cos(angle)
        sy = CENTER + orbital_r * torch.sin(angle)
        ships = torch.minimum(
            torch.randint(5, 100, (B, K), generator=gen, device=dev),
            torch.randint(5, 100, (B, K), generator=gen, device=dev),
        )
        on_board = (sx + r <= BOARD_SIZE) & (sx - r >= 0) & (sy + r <= BOARD_SIZE) & (sy - r >= 0)
        axis_ok = ((sx - CENTER) >= r + 5) & ((sy - CENTER) >= r + 5)
        want = (nstat[:, None] < 3) & (min_orb <= max_orb) & on_board & axis_ok
        place_k(sx, sy, r, prod, ships, orbital_r, no_rot, want)

    # Phase 2: fill to target group count and ensure >= 1 orbiting group
    for it in range(40):
        need = (ngrp < num_groups) | (norb < 1)
        if it % 4 == 0 and not bool(need.any()):
            break
        prod, r = randprod()
        lo, span = CENTER + 15.0, (BOARD_SIZE - 5.0) - (CENTER + 15.0)
        sx = lo + (span - r) * torch.rand(B, K, generator=gen, device=dev, dtype=f64)
        sy = lo + (span - r) * torch.rand(B, K, generator=gen, device=dev, dtype=f64)
        orbital_r = torch.hypot(sx - CENTER, sy - CENTER)
        is_rot = (orbital_r + r) < ROTATION_RADIUS_LIMIT
        ships = torch.randint(5, 31, (B, K), generator=gen, device=dev)
        far_sun = orbital_r >= (SUN_RADIUS + r + 10.0)
        bounds_ok = is_rot | (
            (sx + r <= BOARD_SIZE) & (sx - r >= 0) & (sy + r <= BOARD_SIZE) & (sy - r >= 0)
        )
        want = need[:, None] & far_sun & bounds_ok & (is_rot | (ngrp < num_groups)[:, None])
        place_k(sx, sy, r, prod, ships, orbital_r, is_rot, want)

    return {
        "cx": cx,
        "cy": cy,
        "cr": cr,
        "cprod": cprod,
        "cships": cships,
        "crot": crot,
        "calive": calive,
        "ngrp": ngrp,
        "nstat": nstat,
        "norb": norb,
    }


def _compact_comets(cg_spawn, cg_ships, cg_len, cg_paths, cg_n):
    """Move valid comet groups (``spawn >= 0``) to the leading slots."""
    order = torch.argsort((cg_spawn < 0).int(), dim=1, stable=True)

    def gather(t: torch.Tensor) -> torch.Tensor:
        return torch.gather(t, 1, order)

    cg_spawn = gather(cg_spawn)
    cg_ships = gather(cg_ships)
    cg_len = gather(cg_len)
    cg_paths = torch.gather(cg_paths, 1, order[:, :, None, None, None].expand_as(cg_paths))
    return {
        "cg_spawn": cg_spawn,
        "cg_ships": cg_ships,
        "cg_len": cg_len,
        "cg_paths": cg_paths,
        "cg_n": cg_n,
    }


def _gen_comets_fast(
    B: int, pl, av, device: torch.device, gen: torch.Generator, comet_speed, spawn_steps, n_attempts=80
):
    """Vectorized rejection sampling of elliptical comet trajectories."""
    f64 = torch.float64
    cf = torch.float32
    dev = device
    G = len(spawn_steps)
    cg_spawn = torch.full((B, G), -1, dtype=torch.int64, device=dev)
    cg_ships = torch.zeros((B, G), dtype=torch.int64, device=dev)
    cg_len = torch.zeros((B, G), dtype=torch.int64, device=dev)
    cg_paths = torch.zeros((B, G, 4, 40, 2), dtype=f64, device=dev)
    cg_n = torch.zeros(B, dtype=torch.int64, device=dev)

    t = 0.3 * _PI + 1.4 * _PI * torch.arange(_DENSE, device=dev, dtype=cf) / (_DENSE - 1)
    cos_t, sin_t = torch.cos(t), torch.sin(t)
    base_targets = (torch.arange(_MAXW, device=dev, dtype=cf) + 1) * comet_speed
    kk = torch.arange(40, device=dev)

    px, py, pr, prot, palive = pl["cx"], pl["cy"], pl["cr"], pl["crot"], pl["calive"]
    pxf, pyf, prf = px.float(), py.float(), pr.float()
    porbf = torch.hypot(pxf - CENTER, pyf - CENTER)
    pang0f = torch.atan2(pyf - CENTER, pxf - CENTER)
    avf = av.float()

    def roll_ships(n: int) -> torch.Tensor:
        return torch.randint(1, 100, (n,), generator=gen, device=dev)

    for gi, s in enumerate(spawn_steps):
        act = torch.arange(B, device=dev)
        gstep = (s - 1 + kk).float()
        for _ in range(n_attempts):
            Ba = int(act.numel())
            if Ba == 0:
                break
            e = 0.75 + 0.18 * torch.rand(Ba, generator=gen, device=dev, dtype=cf)
            a = 60.0 + 90.0 * torch.rand(Ba, generator=gen, device=dev, dtype=cf)
            phi = _PI / 6 + (_PI / 3 - _PI / 6) * torch.rand(
                Ba, generator=gen, device=dev, dtype=cf
            )
            peri_ok = a * (1.0 - e) >= (SUN_RADIUS + COMET_RADIUS)
            bb = a * torch.sqrt(1.0 - e * e)
            c = a * e
            ex = c[:, None] + a[:, None] * cos_t[None, :]
            ey = bb[:, None] * sin_t[None, :]
            cph, sph = torch.cos(phi)[:, None], torch.sin(phi)[:, None]
            x = CENTER + ex * cph - ey * sph
            y = CENTER + ex * sph + ey * cph

            seg = torch.sqrt((x[:, 1:] - x[:, :-1]) ** 2 + (y[:, 1:] - y[:, :-1]) ** 2)
            cum = torch.cumsum(seg, dim=1)
            idx = torch.searchsorted(
                cum.contiguous(), base_targets[None, :].expand(Ba, -1).contiguous()
            )
            valid_wp = idx < (_DENSE - 1)
            idx = idx.clamp(max=_DENSE - 2) + 1
            wx = torch.cat([x[:, :1], torch.gather(x, 1, idx)], dim=1)
            wy = torch.cat([y[:, :1], torch.gather(y, 1, idx)], dim=1)
            valid_wp = torch.cat([torch.ones(Ba, 1, dtype=torch.bool, device=dev), valid_wp], dim=1)

            onb = (wx >= 0) & (wx <= BOARD_SIZE) & (wy >= 0) & (wy <= BOARD_SIZE) & valid_wp
            W1 = onb.shape[1]
            ramp = torch.arange(W1, device=dev)
            any_on = onb.any(dim=1)
            first = torch.where(onb, ramp[None, :], W1).min(dim=1).values
            last = torch.where(onb, ramp[None, :], -1).max(dim=1).values
            length = (last - first + 1).clamp(min=0)
            len_ok = any_on & (length >= 5) & (length <= 40)

            gi_idx = (first[:, None] + kk[None, :]).clamp(max=W1 - 1)
            in_seg = kk[None, :] < length[:, None]
            vx = torch.gather(wx, 1, gi_idx)
            vy = torch.gather(wy, 1, gi_idx)
            sx = torch.stack([vy, BOARD_SIZE - vx, vx, BOARD_SIZE - vy], dim=2)
            sy = torch.stack([vx, vy, BOARD_SIZE - vy, BOARD_SIZE - vx], dim=2)
            sun_d = torch.sqrt((sx - CENTER) ** 2 + (sy - CENTER) ** 2)
            sun_bad = (sun_d < (SUN_RADIUS + COMET_RADIUS)) & in_seg[:, :, None]

            apx, apy, apr = pxf[act], pyf[act], prf[act]
            aprot, apal, aporb, apang = prot[act], palive[act], porbf[act], pang0f[act]
            ang = apang[:, None, :] + avf[act][:, None, None] * gstep[None, :, None]
            ppx = torch.where(
                aprot[:, None, :], CENTER + aporb[:, None, :] * torch.cos(ang), apx[:, None, :]
            )
            ppy = torch.where(
                aprot[:, None, :], CENTER + aporb[:, None, :] * torch.sin(ang), apy[:, None, :]
            )
            buf = apr[:, None, :] + torch.where(aprot[:, None, :], COMET_RADIUS, COMET_RADIUS + 0.5)
            d2 = (sx[:, :, :, None] - ppx[:, :, None, :]) ** 2 + (
                sy[:, :, :, None] - ppy[:, :, None, :]
            ) ** 2
            pl_bad = (
                (d2 < (buf[:, :, None, :] ** 2))
                & apal[:, None, None, :]
                & in_seg[:, :, None, None]
            )
            bad = sun_bad.any(dim=(1, 2)) | pl_bad.any(dim=(1, 2, 3))

            accept = peri_ok & len_ok & ~bad
            if not bool(accept.any()):
                continue
            ships = torch.minimum(
                torch.minimum(roll_ships(Ba), roll_ships(Ba)),
                torch.minimum(roll_ships(Ba), roll_ships(Ba)),
            )
            paths = torch.stack([sx, sy], dim=3).permute(0, 2, 1, 3)
            tgt = act[accept]
            cg_paths[tgt, gi] = paths[accept].double()
            cg_len[tgt, gi] = length[accept]
            cg_spawn[tgt, gi] = s
            cg_ships[tgt, gi] = ships[accept]
            act = act[~accept]
        cg_n += (cg_spawn[:, gi] >= 0).long()

    return _compact_comets(cg_spawn, cg_ships, cg_len, cg_paths, cg_n)


def reset_batch_fast(B: int, cfg: GameConfig, device, seed: int = 0) -> BatchState:
    """Mint ``B`` distributionally faithful Orbit Wars boards directly on ``device``."""
    f64 = torch.float64
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    ar = torch.arange(B, device=dev)

    av = 0.025 + 0.025 * torch.rand(B, generator=gen, device=dev, dtype=f64)
    pl = _gen_planets_fast(B, dev, gen)
    comets = _gen_comets_fast(B, pl, av, dev, gen, cfg.comet_speed, COMET_SPAWN_STEPS)

    lmax = comets["cg_paths"].shape[3]
    st = BatchState.empty(B, cfg, dev, lmax=lmax)
    alive = pl["calive"]
    slots = torch.arange(P_MAX, device=dev)[None, :].expand(B, P_MAX)
    st.p_alive.copy_(alive)
    st.p_id = torch.where(alive, slots, st.p_id)
    st.p_owner = torch.where(alive, torch.full_like(st.p_owner, NEUTRAL_OWNER), st.p_owner)
    st.p_x.copy_(pl["cx"])
    st.p_y.copy_(pl["cy"])
    st.p_radius.copy_(pl["cr"])
    st.p_ships.copy_(pl["cships"])
    st.p_prod.copy_(pl["cprod"])
    st.p_is_orbiting.copy_(pl["crot"] & alive)
    st.p_init_x.copy_(pl["cx"])
    st.p_init_y.copy_(pl["cy"])
    st.n_orig.copy_(pl["ngrp"] * 4)
    st.angular_velocity.copy_(av)

    ngrp = pl["ngrp"].clamp(min=1)
    home = (
        (torch.rand(B, generator=gen, device=dev, dtype=f64) * ngrp.double())
        .long()
        .clamp(max=ngrp - 1)
    )
    base = home * 4
    assign = ((0, 0), (3, 1)) if cfg.n_players == 2 else tuple((j, j) for j in range(4))
    for copy, player in assign:
        slot = base + copy
        st.p_owner[ar, slot] = player
        st.p_ships[ar, slot] = HOME_SHIPS

    st.cg_n.copy_(comets["cg_n"])
    st.cg_spawn.copy_(comets["cg_spawn"])
    st.cg_ships.copy_(comets["cg_ships"])
    st.cg_len.copy_(comets["cg_len"])
    st.cg_paths.copy_(comets["cg_paths"])
    return st
