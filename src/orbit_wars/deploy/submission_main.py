"""Kaggle Simulations entrypoint (copied to ``main.py`` at the submission bundle root).

Handles:
1. Promoting the bundle root and vendored Python-version-matched wheels (``deps-cp3XX``)
   to the front of ``sys.path`` (the Kaggle runtime ships an older numba incompatible
   with its NumPy 2.x).
2. Dispatching separate 2-player and 4-player :class:`OrbitNet` checkpoints and
   calibration knobs (``size_bias`` / optional ``count_bias``) configured in
   ``deploy.json`` on turn 0 based on the number of active home-planet owners.
3. Running either as a live Kaggle submission (exposing ``agent(obs)``) or in
   ``ORBIT_MODE=selftest`` to verify both 2p and 4p paths locally.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from orbit_wars.agents.cpu_agent import OrbitNetCPUAgent


def bootstrap_bundle_paths(bundle_dir: str | Path | None) -> None:
    """Promote bundle root and extract version-matched vendored wheels if present."""
    if not bundle_dir:
        return
    bundle = str(bundle_dir)
    if not sys.path or sys.path[0] != bundle:
        sys.path.insert(0, bundle)

    minor = sys.version_info.minor
    deps_dir = os.path.join(bundle, f"deps-cp3{minor}")
    deps_xz = os.path.join(bundle, f"deps-cp3{minor}.tar.xz")
    if not os.path.isdir(deps_dir) and os.path.isfile(deps_xz):
        ex = os.path.join(tempfile.gettempdir(), f"orbit_deps_cp3{minor}")
        if not os.path.isdir(ex):
            part = ex + ".part"
            os.makedirs(part, exist_ok=True)
            with tarfile.open(deps_xz, "r:xz") as tar:
                tar.extractall(part)
            os.replace(part, ex)
        deps_dir = ex
    if os.path.isdir(deps_dir) and deps_dir not in sys.path:
        sys.path.insert(0, deps_dir)


def load_deploy_config(bundle_dir: str | Path) -> dict:
    cfg_path = Path(bundle_dir) / "deploy.json"
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def build_dispatch_agent(
    bundle_dir: str | Path,
    cfg: dict | None = None,
    *,
    agent_2p: OrbitNetCPUAgent | None = None,
    agent_4p: OrbitNetCPUAgent | None = None,
    timed: bool = True,
):
    """Build a Kaggle ``agent(obs)`` callable dispatching between 2p and 4p OrbitNet agents."""
    bundle = Path(bundle_dir)
    cfg = load_deploy_config(bundle) if cfg is None else cfg

    import torch

    threads = int(os.environ.get("ORBIT_TORCH_THREADS") or cfg.get("torch_threads", 2))
    torch.set_num_threads(threads)
    if cfg.get("profile_timing"):
        os.environ["ORBIT_PROFILE"] = "1"

    def _build_slot(spec: dict, n_players: int) -> OrbitNetCPUAgent:
        ckpt = Path(spec["checkpoint"])
        if not ckpt.is_absolute():
            ckpt = bundle / ckpt
        return OrbitNetCPUAgent(
            checkpoint=ckpt,
            n_players=n_players,
            count_bias=float(spec.get("count_bias", 0.0)),
            size_bias=float(spec.get("size_bias", 0.0)),
        )

    a2 = agent_2p if agent_2p is not None else _build_slot(cfg["agent_2p"], n_players=2)
    a4 = agent_4p if agent_4p is not None else _build_slot(cfg["agent_4p"], n_players=4)
    picked: list[OrbitNetCPUAgent] = []
    turn_idx = [0]

    def agent(obs: dict, *_args) -> list[list]:
        t0 = time.perf_counter()
        if not picked:
            owners = {
                p[1] for p in (obs.get("planets") or []) if isinstance(p[1], int) and p[1] >= 0
            }
            picked.append(a4 if len(owners) >= 3 else a2)
        moves = picked[0].act(obs)
        turn_idx[0] += 1
        if timed:
            ms = (time.perf_counter() - t0) * 1e3
            fmt = "4p" if picked[0] is a4 else "2p"
            print(f"[orbitnet-{fmt}] turn {turn_idx[0]} {ms:.0f}ms", flush=True)
        return moves

    return agent


def _locate_bundle() -> str:
    found = next(
        (p for p in reversed(sys.path) if p and os.path.isfile(os.path.join(p, "deploy.json"))),
        None,
    )
    if found:
        return found
    return os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()


def _run_selftest(bundle: str) -> None:
    import logging

    logging.disable(logging.INFO)
    from kaggle_environments import make

    for n_players in (2, 4):
        env = make("orbit_wars", configuration={"seed": 1, "episodeSteps": 40}, debug=True)
        agents = [build_dispatch_agent(bundle, timed=False) for _ in range(n_players)]
        env.run(agents)
        final = env.steps[-1]
        print(
            f"[selftest] {n_players}p -> statuses={[s.status for s in final]} "
            f"rewards={[s.reward for s in final]}",
            flush=True,
        )


if __name__ == "__main__" or "kaggle_simulations" in _locate_bundle():
    _bundle = _locate_bundle()
    bootstrap_bundle_paths(_bundle)
    _mode = os.environ.get(
        "ORBIT_MODE",
        "submission" if "kaggle_simulations" in _bundle else "selftest",
    )
    if _mode == "submission":
        agent = build_dispatch_agent(_bundle, timed=True)
    elif os.path.isfile(os.path.join(_bundle, "deploy.json")):
        _run_selftest(_bundle)
