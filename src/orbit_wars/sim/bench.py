"""Throughput benchmark for the batched GPU Orbit Wars simulator."""

from __future__ import annotations

import argparse
import dataclasses
import time

import torch

from .config import GameConfig
from .generate import reset_batch
from .step import Moves, step


def _tiled_state(B: int, n_players: int, device: str, n_distinct: int = 16):
    st = reset_batch(list(range(n_distinct)), GameConfig(n_players), device, kind="fast")
    idx = torch.arange(B, device=device) % n_distinct
    for f in dataclasses.fields(st):
        v = getattr(st, f.name)
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n_distinct:
            setattr(st, f.name, v[idx].contiguous())
    st.comet_schedule = [st.comet_schedule[i % n_distinct] for i in range(B)]
    return st


def _seed_ownership(st, n_players: int, gen: torch.Generator) -> None:
    owner = torch.randint(0, n_players, st.p_owner.shape, device=st.device, generator=gen)
    st.p_owner = torch.where(st.p_alive, owner, st.p_owner)


def _rand_moves(B: int, n_players: int, M: int, gen: torch.Generator, device: str) -> Moves:
    slot = torch.randint(0, 32, (B, M), device=device, generator=gen)
    angle = (
        torch.rand((B, M), device=device, generator=gen, dtype=torch.float64) * 6.283185307179586
    )
    ships = torch.randint(1, 25, (B, M), device=device, generator=gen)
    player = torch.randint(0, n_players, (B, M), device=device, generator=gen)
    return Moves(slot, angle, ships, player)


def bench(B: int, n_players: int, steps: int = 80, warmup: int = 20, M: int = 6, device: str = "cuda"):
    st = _tiled_state(B, n_players, device)
    gen = torch.Generator(device=device).manual_seed(0)
    _seed_ownership(st, n_players, gen)
    for _ in range(warmup):
        step(st, _rand_moves(B, n_players, M, gen, device))
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step(st, _rand_moves(B, n_players, M, gen, device))
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fleets = int(st.f_alive.sum().item() / B)
    mem = torch.cuda.max_memory_allocated() / 1e9 if str(device).startswith("cuda") else 0.0
    print(
        f"  B={B:5d} {n_players}p | {steps / dt:8.1f} env-steps/s | {B * steps / dt:12,.0f} tx/s "
        f"| {1000 * dt / steps:6.1f} ms/step | ~{fleets:4d} fleets/env | {mem:5.1f} GB peak",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Benchmark batched Orbit Wars simulator throughput.")
    ap.add_argument("--b", type=int, default=None, help="Single batch size (default: sweep).")
    ap.add_argument("--players", type=int, choices=[2, 4], default=None)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    dev_name = (
        torch.cuda.get_device_name() if str(args.device).startswith("cuda") else "CPU"
    )
    print(f"torch {torch.__version__} | {dev_name}")
    players = [args.players] if args.players else [2, 4]
    bs = [args.b] if args.b else ([256, 1024, 4096, 8192] if str(args.device).startswith("cuda") else [32, 128])
    for p in players:
        print(f"--- {p}-player ---", flush=True)
        for B in bs:
            if str(args.device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
            try:
                bench(B, p, steps=args.steps, device=args.device)
            except torch.cuda.OutOfMemoryError:
                print(f"  B={B:5d} {p}p | OOM", flush=True)
                torch.cuda.empty_cache()
                break


if __name__ == "__main__":
    main()
