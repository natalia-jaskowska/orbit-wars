"""Bit-exact kinematic reachability grids (Numba CPU + batched Numba CUDA)."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .config import BOARD_SIZE, CENTER, SUN_RADIUS
from .kinematics import (
    MAX_SPEED,
    _first_connect,
    _fleet_speeds,
    _reach_horizon,
    _reach_inputs,
)

N_FRACTIONS = 100
FLIGHT_CAP = 50
_LN1000 = math.log(1000.0)
_RBOARD = float(BOARD_SIZE)
_RCENTER = float(CENTER)
_RSUN = float(SUN_RADIUS)


@njit(inline="always")
def _speed(d):
    if d <= 1:
        return 1.0
    s = 1.0 + 5.0 * (math.log(d) / _LN1000) ** 1.5
    return 6.0 if s > 6.0 else s


@njit(cache=False)
def _reach_frac_kernel(centers, srad, bx, by, radii, last_arr, garrison, cap, nf):
    n = centers.shape[0]
    res = np.zeros((n, n, nf), np.int64)
    for s in range(n):
        cx = centers[s, 0]
        cy = centers[s, 1]
        off = srad[s] + 0.1
        g = garrison[s]
        for t in range(n):
            if s == t:
                continue
            lt = last_arr[t]
            rt = radii[t]
            bxt = bx[t]
            byt = by[t]
            for fi in range(nf):
                size = int((fi + 1) * g / nf + 0.5)
                if size >= 1:
                    _, ht = _first_connect(cx, cy, off, _speed(size), bxt, byt, lt, rt)
                    if 0 < ht <= cap:
                        res[s, t, fi] = ht
    return res


def reach_grid(obs, turn: int, n_fractions: int = N_FRACTIONS, cap: int = FLIGHT_CAP) -> np.ndarray:
    """Compute ``(N, N, n_fractions)`` arrival turns by source-garrison fraction (0 = unreachable)."""
    _, _, pos, present, radius = _reach_inputs(obs, turn)
    n = len(radius)
    if n == 0:
        return np.zeros((0, 0, n_fractions), np.int64)
    bx = np.ascontiguousarray(pos[:, :, 0].T)
    by = np.ascontiguousarray(pos[:, :, 1].T)
    centers = np.ascontiguousarray(pos[0])
    srad = np.ascontiguousarray(radius)
    garrison = np.array([int(p[5]) for p in obs["planets"]], dtype=np.int64)
    last = np.array(
        [
            pos.shape[0] if present[:, b].all() else int(np.argmax(~present[:, b]))
            for b in range(n)
        ],
        dtype=np.int64,
    )
    return _reach_frac_kernel(centers, srad, bx, by, radius, last, garrison, cap, n_fractions)


def reach_horizon_1ship() -> int:
    """Trajectory horizon required for the slowest (1-ship) fleet."""
    return _reach_horizon(float(_fleet_speeds(np.array([1]), MAX_SPEED)[0]))


_CUDA_KERNEL = None


def _build_cuda_kernel():
    """Lazily compile and return the batched CUDA reachability kernel."""
    global _CUDA_KERNEL
    if _CUDA_KERNEL is not None:
        return _CUDA_KERNEL
    from numba import cuda

    board, center, sun = _RBOARD, _RCENTER, _RSUN
    ln1000 = _LN1000

    @cuda.jit(device=True, inline=True)
    def _speed_d(d):
        if d <= 1:
            return 1.0
        s = 1.0 + 5.0 * (math.log(d) / ln1000) ** 1.5
        return 6.0 if s > 6.0 else s

    @cuda.jit(device=True, inline=True)
    def _swept_d(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
        d0x = ax - p0x
        d0y = ay - p0y
        dvx = (bx - ax) - (p1x - p0x)
        dvy = (by - ay) - (p1y - p0y)
        a = dvx * dvx + dvy * dvy
        b = 2.0 * (d0x * dvx + d0y * dvy)
        c = d0x * d0x + d0y * d0y - r * r
        if a < 1e-12:
            return c <= 0.0
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return False
        sq = math.sqrt(disc)
        return (-b + sq) / (2.0 * a) >= 0.0 and (-b - sq) / (2.0 * a) <= 1.0

    @cuda.jit(device=True, inline=True)
    def _point_seg_d(px, py, ax, ay, bx, by):
        vx = bx - ax
        vy = by - ay
        l2 = vx * vx + vy * vy
        if l2 == 0.0:
            t = 0.0
        else:
            t = ((px - ax) * vx + (py - ay) * vy) / l2
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx = px - (ax + t * vx)
        dy = py - (ay + t * vy)
        return math.sqrt(dx * dx + dy * dy)

    @cuda.jit(device=True, inline=True)
    def _sim_hit_d(sx, sy, vx, vy, bxg, byg, b, t, last, r):
        fox = sx
        foy = sy
        tk = 1
        while tk < last:
            fnx = sx + tk * vx
            fny = sy + tk * vy
            if _swept_d(
                fox,
                foy,
                fnx,
                fny,
                bxg[b, t, tk - 1],
                byg[b, t, tk - 1],
                bxg[b, t, tk],
                byg[b, t, tk],
                r,
            ):
                return tk
            if fnx < 0.0 or fnx > board or fny < 0.0 or fny > board:
                return 0
            if _point_seg_d(center, center, fox, foy, fnx, fny) < sun:
                return 0
            fox = fnx
            foy = fny
            tk += 1
        return 0

    @cuda.jit(device=True, inline=True)
    def _first_connect_d(cx, cy, off, v, bxg, byg, b, t, last, r):
        k = 1
        while k < last:
            dx = bxg[b, t, k] - cx
            dy = byg[b, t, k] - cy
            if off + k * v + r >= math.sqrt(dx * dx + dy * dy):
                break
            k += 1
        while k < last:
            dx = bxg[b, t, k] - cx
            dy = byg[b, t, k] - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist >= 1e-9:
                theta = math.atan2(dy, dx)
                dirx = math.cos(theta)
                diry = math.sin(theta)
                ht = _sim_hit_d(
                    cx + off * dirx,
                    cy + off * diry,
                    dirx * v,
                    diry * v,
                    bxg,
                    byg,
                    b,
                    t,
                    last,
                    r,
                )
                if ht > 0:
                    return ht
            k += 1
        return 0

    @cuda.jit
    def _kernel(centers, off, bxg, byg, radius, garrison, last, valid, cap, F, res):
        i = cuda.grid(1)
        B, N = off.shape
        if i >= B * N * N * F:
            return
        fi = i % F
        t = (i // F) % N
        s = (i // (F * N)) % N
        b = i // (F * N * N)
        if s == t or not valid[b, s] or not valid[b, t]:
            res[b, s, t, fi] = 0
            return
        size = int((fi + 1) * garrison[b, s] / F + 0.5)
        if size < 1:
            res[b, s, t, fi] = 0
            return
        ht = _first_connect_d(
            centers[b, s, 0],
            centers[b, s, 1],
            off[b, s],
            _speed_d(size),
            bxg,
            byg,
            b,
            t,
            last[b, t],
            radius[b, t],
        )
        res[b, s, t, fi] = ht if (0 < ht <= cap) else 0

    _CUDA_KERNEL = _kernel
    return _kernel


@njit(inline="always", cache=False)
def _speed_c(d):
    if d <= 1:
        return 1.0
    s = 1.0 + 5.0 * (math.log(d) / _LN1000) ** 1.5
    return 6.0 if s > 6.0 else s


@njit(inline="always", cache=False)
def _swept_c(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
    d0x = ax - p0x
    d0y = ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    return (-b + sq) / (2.0 * a) >= 0.0 and (-b - sq) / (2.0 * a) <= 1.0


@njit(inline="always", cache=False)
def _point_seg_c(px, py, ax, ay, bx, by):
    vx = bx - ax
    vy = by - ay
    l2 = vx * vx + vy * vy
    if l2 == 0.0:
        t = 0.0
    else:
        t = ((px - ax) * vx + (py - ay) * vy) / l2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return math.sqrt(dx * dx + dy * dy)


@njit(inline="always", cache=False)
def _sim_hit_c(sx, sy, vx, vy, bxg, byg, b, t, last, r):
    fox = sx
    foy = sy
    tk = 1
    while tk < last:
        fnx = sx + tk * vx
        fny = sy + tk * vy
        if _swept_c(
            fox,
            foy,
            fnx,
            fny,
            bxg[b, t, tk - 1],
            byg[b, t, tk - 1],
            bxg[b, t, tk],
            byg[b, t, tk],
            r,
        ):
            return tk
        if fnx < 0.0 or fnx > _RBOARD or fny < 0.0 or fny > _RBOARD:
            return 0
        if _point_seg_c(_RCENTER, _RCENTER, fox, foy, fnx, fny) < _RSUN:
            return 0
        fox = fnx
        foy = fny
        tk += 1
    return 0


@njit(inline="always", cache=False)
def _first_connect_c(cx, cy, off, v, bxg, byg, b, t, last, r):
    k = 1
    while k < last:
        dx = bxg[b, t, k] - cx
        dy = byg[b, t, k] - cy
        if off + k * v + r >= math.sqrt(dx * dx + dy * dy):
            break
        k += 1
    while k < last:
        dx = bxg[b, t, k] - cx
        dy = byg[b, t, k] - cy
        dist = math.sqrt(dx * dx + dy * dy)
        if dist >= 1e-9:
            theta = math.atan2(dy, dx)
            dirx = math.cos(theta)
            diry = math.sin(theta)
            ht = _sim_hit_c(
                cx + off * dirx,
                cy + off * diry,
                dirx * v,
                diry * v,
                bxg,
                byg,
                b,
                t,
                last,
                r,
            )
            if ht > 0:
                return ht
        k += 1
    return 0


@njit(cache=False)
def _reach_grid_cpu_kernel(centers, off, bxg, byg, radius, garrison, last, valid, cap, F, res):
    B, N = off.shape
    for b in range(B):
        for s in range(N):
            for t in range(N):
                for fi in range(F):
                    if s == t or not valid[b, s] or not valid[b, t]:
                        res[b, s, t, fi] = 0
                        continue
                    size = int((fi + 1) * garrison[b, s] / F + 0.5)
                    if size < 1:
                        res[b, s, t, fi] = 0
                        continue
                    ht = _first_connect_c(
                        centers[b, s, 0],
                        centers[b, s, 1],
                        off[b, s],
                        _speed_c(size),
                        bxg,
                        byg,
                        b,
                        t,
                        last[b, t],
                        radius[b, t],
                    )
                    res[b, s, t, fi] = ht if (0 < ht <= cap) else 0


def reach_grid_cpu(traj: dict, cap: int = FLIGHT_CAP, nf: int | None = None) -> np.ndarray:
    """Bit-exact Numba CPU reachability grid ``[B, N, N, nf]`` int16 from a trajectory dict."""
    centers = np.ascontiguousarray(traj["centers"].cpu().numpy())
    off = np.ascontiguousarray(traj["off"].cpu().numpy())
    bxg = np.ascontiguousarray(traj["bx"].cpu().numpy())
    byg = np.ascontiguousarray(traj["by"].cpu().numpy())
    radius = np.ascontiguousarray(traj["radius"].cpu().numpy())
    garrison = np.ascontiguousarray(traj["garrison"].cpu().numpy())
    valid = np.ascontiguousarray(traj["valid"].cpu().numpy())
    last = np.minimum(traj["last"].cpu().numpy(), cap + 1).astype(np.int64)
    B, N = off.shape
    F = nf if nf is not None else N_FRACTIONS
    res = np.empty((B, N, N, F), dtype=np.int16)
    _reach_grid_cpu_kernel(
        centers, off, bxg, byg, radius, garrison, last, valid, int(cap), int(F), res
    )
    return res
