"""Engine-exact Numba/NumPy kinematics helpers mirroring the Orbit Wars interpreter."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .config import (
    BOARD_SIZE,
    CENTER,
    DEFAULT_SHIP_SPEED,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
)

MAX_SPEED = DEFAULT_SHIP_SPEED
_BOARD_DIAGONAL = BOARD_SIZE * math.sqrt(2.0)


def _get(obs, key: str, default):
    if isinstance(obs, dict):
        return obs.get(key, default)
    return getattr(obs, key, default)


def _comet_map(obs):
    m = {}
    for group in _get(obs, "comets", []) or []:
        base = int(group["path_index"])
        for i, pid in enumerate(group["planet_ids"]):
            m[pid] = (np.asarray(group["paths"][i], dtype=np.float64), base)
    return m


def _fleet_speeds(ships, max_speed: float = MAX_SPEED) -> np.ndarray:
    ships = np.asarray(ships, dtype=np.float64)
    speed = 1.0 + (max_speed - 1.0) * (np.log(ships) / math.log(1000.0)) ** 1.5
    return np.minimum(speed, max_speed)


def _reach_horizon(speed: float) -> int:
    return max(1, min(500, int(math.ceil(_BOARD_DIAGONAL / float(speed))) + 2))


def _swept_roots(a, b, c):
    out = np.zeros(np.shape(a), dtype=bool)
    small = a < 1e-12
    out[small] = c[small] <= 0.0
    big = ~small
    disc = b * b - 4.0 * a * c
    ok = big & (disc >= 0.0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    denom = np.where(big, 2.0 * a, 1.0)
    t_lo = (-b - sq) / denom
    t_hi = (-b + sq) / denom
    out |= ok & (t_hi >= 0.0) & (t_lo <= 1.0)
    return out


def _swept_hit(f_old, f_new, p_old, p_new, radius):
    d0 = f_old[:, None, :] - p_old[None, :, :]
    dv = (f_new - f_old)[:, None, :] - (p_new - p_old)[None, :, :]
    a = np.einsum("mpk,mpk->mp", dv, dv)
    b = 2.0 * np.einsum("mpk,mpk->mp", d0, dv)
    c = np.einsum("mpk,mpk->mp", d0, d0) - radius[None, :] ** 2
    return _swept_roots(a, b, c)


def _point_segment_distance(p, v, w):
    vw = w - v
    l2 = np.einsum("...k,...k->...", vw, vw)
    t = np.einsum("...k,...k->...", p - v, vw) / np.where(l2 == 0.0, 1.0, l2)
    t = np.clip(t, 0.0, 1.0)
    proj = v + t[..., None] * vw
    diff = proj - p
    return np.sqrt(np.einsum("...k,...k->...", diff, diff))


def _planet_trajectories(planets, comet_map, angular_velocity, horizon, rotation_skip=0):
    p = len(planets)
    ks = np.arange(horizon + 1)
    rot_k = np.maximum(ks - rotation_skip, 0)
    pos = np.zeros((horizon + 1, p, 2), dtype=np.float64)
    present = np.ones((horizon + 1, p), dtype=bool)
    radius = np.array([pl[4] for pl in planets], dtype=np.float64)
    ids = [pl[0] for pl in planets]

    is_comet = np.array([pl[0] in comet_map for pl in planets])
    px = np.array([pl[2] for pl in planets], dtype=np.float64)
    py = np.array([pl[3] for pl in planets], dtype=np.float64)
    orbital_r = np.hypot(px - CENTER, py - CENTER)
    orbiting = (~is_comet) & (orbital_r + radius < ROTATION_RADIUS_LIMIT)
    static = (~is_comet) & (~orbiting)
    if orbiting.any():
        ang = (
            np.arctan2(py[orbiting] - CENTER, px[orbiting] - CENTER)[:, None]
            + angular_velocity * rot_k[None, :]
        )
        pos[:, orbiting, 0] = (CENTER + orbital_r[orbiting][:, None] * np.cos(ang)).T
        pos[:, orbiting, 1] = (CENTER + orbital_r[orbiting][:, None] * np.sin(ang)).T
    pos[:, static, 0] = px[static][None, :]
    pos[:, static, 1] = py[static][None, :]

    for j in np.nonzero(is_comet)[0]:
        path, base = comet_map[planets[j][0]]
        length = path.shape[0]
        pos[:, j, :] = path[np.clip(base + ks, 0, length - 1)]
        present[:, j] = (base + ks) <= length

    return pos, present, radius, ids


def _rotation_skip(obs, turn=None) -> int:
    t = turn if turn is not None else _get(obs, "step", None)
    return 1 if (t is not None and int(t) == 0) else 0


def fleet_collisions(obs) -> dict:
    """Predict the first entity each live fleet hits and after how many turns."""
    planets = list(_get(obs, "planets", []) or [])
    fleets = list(_get(obs, "fleets", []) or [])
    angular_velocity = float(_get(obs, "angular_velocity", 0.0) or 0.0)

    fleet_ids = [f[0] for f in fleets]
    result = dict.fromkeys(fleet_ids)
    if not fleets:
        return result

    comet_map = _comet_map(obs)
    f_pos0 = np.array([[f[2], f[3]] for f in fleets], dtype=np.float64)
    f_angle = np.array([f[4] for f in fleets], dtype=np.float64)
    f_ships = np.array([f[6] for f in fleets], dtype=np.float64)
    f_speed = _fleet_speeds(f_ships, MAX_SPEED)
    f_vel = np.stack([np.cos(f_angle), np.sin(f_angle)], axis=1) * f_speed[:, None]

    horizon = _reach_horizon(float(f_speed.min()))
    p_pos, p_present, p_radius, planet_ids = _planet_trajectories(
        planets, comet_map, angular_velocity, horizon, _rotation_skip(obs)
    )
    n_planets = len(planets)
    center = np.array([CENTER, CENTER], dtype=np.float64)

    alive = np.ones(len(fleets), dtype=bool)
    for k in range(1, horizon + 1):
        if not alive.any():
            break
        live = np.where(alive)[0]
        f_old = f_pos0[live] + (k - 1) * f_vel[live]
        f_new = f_pos0[live] + k * f_vel[live]
        resolved = np.zeros(live.shape[0], dtype=bool)

        if n_planets:
            hit = _swept_hit(f_old, f_new, p_pos[k - 1], p_pos[k], p_radius)
            hit &= p_present[k][None, :]
            any_hit = hit.any(axis=1)
            first = np.argmax(hit, axis=1)
            for m in np.where(any_hit)[0]:
                result[fleet_ids[live[m]]] = (planet_ids[int(first[m])], k)
            alive[live[any_hit]] = False
            resolved |= any_hit

        rem = ~resolved
        if rem.any():
            oob = (
                (f_new[:, 0] < 0.0)
                | (f_new[:, 0] > BOARD_SIZE)
                | (f_new[:, 1] < 0.0)
                | (f_new[:, 1] > BOARD_SIZE)
            )
            kill_oob = rem & oob
            for m in np.where(kill_oob)[0]:
                result[fleet_ids[live[m]]] = (None, k)
            alive[live[kill_oob]] = False
            resolved |= kill_oob

        rem = ~resolved
        if rem.any():
            sun_d = _point_segment_distance(center, f_old, f_new)
            sun_hit = rem & (sun_d < SUN_RADIUS)
            for m in np.where(sun_hit)[0]:
                result[fleet_ids[live[m]]] = (None, k)
            alive[live[sun_hit]] = False

    return result


@njit
def _swept_scalar(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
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


@njit
def _point_seg_scalar(px, py, ax, ay, bx, by):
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


@njit
def _sim_hit(sx, sy, vx, vy, bx, by, last, r):
    fox = sx
    foy = sy
    for t in range(1, last):
        fnx = sx + t * vx
        fny = sy + t * vy
        if _swept_scalar(fox, foy, fnx, fny, bx[t - 1], by[t - 1], bx[t], by[t], r):
            return t
        if fnx < 0.0 or fnx > BOARD_SIZE or fny < 0.0 or fny > BOARD_SIZE:
            return 0
        if _point_seg_scalar(CENTER, CENTER, fox, foy, fnx, fny) < SUN_RADIUS:
            return 0
        fox = fnx
        foy = fny
    return 0


@njit
def _first_connect(cx, cy, off, v, bx, by, last, r):
    k = 1
    while k < last:
        dx = bx[k] - cx
        dy = by[k] - cy
        if off + k * v + r >= math.sqrt(dx * dx + dy * dy):
            break
        k += 1
    while k < last:
        dx = bx[k] - cx
        dy = by[k] - cy
        dist = math.sqrt(dx * dx + dy * dy)
        if dist >= 1e-9:
            theta = math.atan2(dy, dx)
            dirx = math.cos(theta)
            diry = math.sin(theta)
            ht = _sim_hit(cx + off * dirx, cy + off * diry, dirx * v, diry * v, bx, by, last, r)
            if ht > 0:
                return k, ht
        k += 1
    return -1, 0


def _reach_inputs(obs, turn):
    planets = list(_get(obs, "planets", []) or [])
    comet_map = _comet_map(obs)
    angular_velocity = float(_get(obs, "angular_velocity", 0.0) or 0.0)
    garrison = np.array([int(p[5]) for p in planets], dtype=np.int64)
    d_max = int(garrison.max()) if len(planets) else 0
    horizon = _reach_horizon(float(_fleet_speeds([1], MAX_SPEED)[0]))
    pos, present, radius, _ = _planet_trajectories(
        planets, comet_map, angular_velocity, horizon, _rotation_skip(obs, turn)
    )
    return garrison, d_max, pos, present, radius


def reach_turns_pair(obs, a: int, b: int, turn: int) -> np.ndarray:
    """Exact turns for fleet sizes 1..garrison(a) launched from planet ``a`` to reach ``b``."""
    garrison, _, pos, present, radius = _reach_inputs(obs, turn)
    g_a = int(garrison[a])
    if a == b or g_a <= 0:
        return np.zeros(max(g_a, 0), dtype=np.int64)
    speeds = _fleet_speeds(np.arange(1, g_a + 1), MAX_SPEED)
    reach = np.zeros(len(speeds), dtype=np.int64)
    if not present[0, b]:
        return reach
    last = pos.shape[0] if present[:, b].all() else int(np.argmax(~present[:, b]))
    bx = np.ascontiguousarray(pos[:last, b, 0])
    by = np.ascontiguousarray(pos[:last, b, 1])
    off = radius[a] + 0.1
    for si in range(len(speeds)):
        _, ht = _first_connect(
            pos[0, a, 0], pos[0, a, 1], off, float(speeds[si]), bx, by, last, radius[b]
        )
        reach[si] = ht
    return reach
