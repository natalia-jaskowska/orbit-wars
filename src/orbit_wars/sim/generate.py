"""Episode initialization: bit-exact engine reset (``kind='exact'``) and dispatch to GPU fast reset."""

from __future__ import annotations

import functools
import random

import numpy as np
import torch

from .config import (
    CENTER,
    COMET_SPAWN_STEPS,
    HOME_SHIPS,
    P_MAX,
    ROTATION_RADIUS_LIMIT,
    GameConfig,
)
from .state import BatchState


def _reset_one(seed: int, n_players: int, comet_speed: float):
    """Replicate the ``kaggle_environments`` Orbit Wars reset RNG sequence for one episode."""
    from kaggle_environments.envs.orbit_wars.orbit_wars import (
        generate_comet_paths,
        generate_planets,
    )

    rng = random.Random(seed)
    angular_velocity = rng.uniform(0.025, 0.05)
    planets = generate_planets(rng)
    initial_planets = [p[:] for p in planets]

    num_groups = len(planets) // 4
    if num_groups > 0:
        home_group = rng.randint(0, num_groups - 1)
        base = home_group * 4
        if n_players == 2:
            for slot in (base, base + 3):
                planets[slot][1] = 0 if slot == base else 1
                planets[slot][5] = HOME_SHIPS
        elif n_players == 4:
            for j in range(4):
                planets[base + j][1] = j
                planets[base + j][5] = HOME_SHIPS

    comet_groups = []
    for s in COMET_SPAWN_STEPS:
        comet_rng = random.Random(f"orbit_wars-comet-{seed}-{s}")
        paths = generate_comet_paths(
            initial_planets,
            angular_velocity,
            s,
            comet_planet_ids=None,
            comet_speed=comet_speed,
            rng=comet_rng,
        )
        if paths is None:
            continue
        ships = min(comet_rng.randint(1, 99) for _ in range(4))
        arr = np.asarray(paths, dtype=np.float64)
        comet_groups.append(
            {
                "spawn_step": s,
                "ships": ships,
                "paths": arr,
                "length": arr.shape[1],
            }
        )
    return angular_velocity, planets, comet_groups


def reset_batch(
    seeds,
    cfg: GameConfig,
    device,
    kind: str = "exact",
    workers: int = 1,
    lmax: int | None = None,
) -> BatchState:
    """Build a :class:`BatchState` of ``len(seeds)`` fresh episodes.

    * ``kind="exact"``: bit-exact with ``kaggle_environments`` (requires ``kaggle-environments``).
    * ``kind="fast"``: GPU-vectorized, distributionally faithful generator (no external engine dep).
    """
    seeds = list(seeds)
    B = len(seeds)
    device = torch.device(device)

    if kind == "fast":
        from .generate_fast import reset_batch_fast

        return reset_batch_fast(B, cfg, device, seed=seeds[0] if seeds else 0)
    if kind != "exact":
        raise ValueError(f"kind must be 'exact' or 'fast', got {kind!r}")

    if workers and workers > 1 and B > 1:
        import multiprocessing as mp

        fn = functools.partial(_reset_one, n_players=cfg.n_players, comet_speed=cfg.comet_speed)
        with mp.get_context("fork").Pool(workers) as pool:
            per_env = pool.map(fn, seeds, chunksize=max(1, B // (workers * 4)))
    else:
        per_env = [_reset_one(s, cfg.n_players, cfg.comet_speed) for s in seeds]

    board_lmax = max((g["length"] for _, _, groups in per_env for g in groups), default=1)
    lmax = board_lmax if lmax is None else max(lmax, board_lmax)
    st = BatchState.empty(B, cfg, device, lmax=lmax)

    p_owner = np.full((B, P_MAX), st.p_owner[0, 0].item(), dtype=np.int64)
    p_id = np.zeros((B, P_MAX), np.int64)
    p_x = np.zeros((B, P_MAX))
    p_y = np.zeros((B, P_MAX))
    p_rad = np.zeros((B, P_MAX))
    p_ships = np.zeros((B, P_MAX), np.int64)
    p_prod = np.zeros((B, P_MAX), np.int64)
    p_alive = np.zeros((B, P_MAX), np.bool_)
    av = np.zeros(B)
    n_orig = np.zeros(B, np.int64)
    cg_n = np.zeros(B, np.int64)
    cg_spawn = np.full((B, 5), -1, np.int64)
    cg_ships = np.zeros((B, 5), np.int64)
    cg_len = np.zeros((B, 5), np.int64)
    cg_paths = np.zeros((B, 5, 4, lmax, 2), np.float64)

    for b, (angular_velocity, planets, comet_groups) in enumerate(per_env):
        n = len(planets)
        if n + 4 > P_MAX:
            raise ValueError(
                f"P_MAX={P_MAX} too small: seed {seeds[b]} has {n} planets (+4 comet slots)"
            )
        av[b] = angular_velocity
        n_orig[b] = n
        arr = np.asarray(planets, dtype=np.float64)
        p_id[b, :n] = arr[:, 0].astype(np.int64)
        p_owner[b, :n] = arr[:, 1].astype(np.int64)
        p_x[b, :n] = arr[:, 2]
        p_y[b, :n] = arr[:, 3]
        p_rad[b, :n] = arr[:, 4]
        p_ships[b, :n] = arr[:, 5].astype(np.int64)
        p_prod[b, :n] = arr[:, 6].astype(np.int64)
        p_alive[b, :n] = True
        st.comet_schedule[b] = comet_groups
        cg_n[b] = len(comet_groups)
        for g, grp in enumerate(comet_groups):
            cg_spawn[b, g] = grp["spawn_step"]
            cg_ships[b, g] = grp["ships"]
            ln = grp["length"]
            cg_len[b, g] = ln
            cg_paths[b, g, :, :ln, :] = grp["paths"]

    orbital_r = np.hypot(p_x - CENTER, p_y - CENTER)
    is_orbiting = p_alive & (orbital_r + p_rad < ROTATION_RADIUS_LIMIT)

    def put(t: torch.Tensor, a: np.ndarray) -> None:
        t.copy_(torch.from_numpy(a).to(device))

    put(st.angular_velocity, av)
    put(st.p_owner, p_owner)
    put(st.p_id, p_id)
    put(st.p_x, p_x)
    put(st.p_y, p_y)
    put(st.p_radius, p_rad)
    put(st.p_ships, p_ships)
    put(st.p_prod, p_prod)
    put(st.p_alive, p_alive)
    put(st.p_init_x, p_x)
    put(st.p_init_y, p_y)
    put(st.p_is_orbiting, is_orbiting)
    put(st.n_orig, n_orig)
    put(st.cg_n, cg_n)
    put(st.cg_spawn, cg_spawn)
    put(st.cg_ships, cg_ships)
    put(st.cg_len, cg_len)
    put(st.cg_paths, cg_paths)
    return st
