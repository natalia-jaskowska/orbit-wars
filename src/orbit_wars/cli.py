"""Unified command-line interface for the Orbit Wars solution (``orbit-wars``)."""

from __future__ import annotations

import argparse
import sys

import torch

from orbit_wars.agents.baselines import LeadBaseline, NearestBaseline
from orbit_wars.agents.gpu_agent import OrbitNetGPUAgent
from orbit_wars.eval.arena import RunTiming, evaluate_matchup
from orbit_wars.sim import bench as sim_bench
from orbit_wars.training import bc as train_bc
from orbit_wars.training import calibration
from orbit_wars.training import extract_replays
from orbit_wars.training import ppo as train_ppo


def _build_agent(spec: str, device: str):
    if spec == "nearest":
        return NearestBaseline()
    if spec == "lead":
        return LeadBaseline()
    # Format: ckpt.pt[:count_bias=0.0,size_bias=0.0]
    path, _, rest = spec.partition(":")
    kwargs: dict[str, float] = {}
    if rest:
        for item in rest.split(","):
            k, _, v = item.partition("=")
            kwargs[k.strip()] = float(v.strip())
    return OrbitNetGPUAgent(
        checkpoint=path,
        device=device,
        count_bias=kwargs.get("count_bias", 0.0),
        size_bias=kwargs.get("size_bias", 0.0),
    )


def _cmd_eval(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="orbit-wars eval", description="GPU-batched head-to-head match.")
    ap.add_argument("agents", nargs="+", help="2 or 4 agent specs: 'nearest', 'lead', or 'model.pt[:count_bias=...,size_bias=...]'.")
    ap.add_argument("-n", "--games", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episode-steps", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if len(args.agents) not in (2, 4):
        raise SystemExit("Provide exactly 2 (1v1) or 4 (FFA) agent specs.")
    competitors = [_build_agent(spec, args.device) for spec in args.agents]
    timing = RunTiming()
    timing.label(competitors, [f"P{i}:{spec}" for i, spec in enumerate(args.agents)])
    stats = evaluate_matchup(
        competitors,
        games=args.games,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        episode_steps=args.episode_steps,
        timing=timing,
    )
    print(f"{'agent':<28}{'win':>6}{'tie':>6}{'loss':>6}{'win%':>8}{'avg_score':>11}")
    print("-" * 65)
    for i, (spec, st) in enumerate(zip(args.agents, stats, strict=True)):
        print(
            f"P{i}:{spec:<25}{int(st['win']):>6}{int(st['tie']):>6}{int(st['loss']):>6}"
            f"{100.0 * st['win'] / args.games:>7.1f}%{st['score'] / args.games:>11.1f}"
        )
    print("\n" + timing.format())


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "sim-bench": sim_bench.main,
        "extract": extract_replays.main,
        "train-bc": train_bc.main,
        "train-ppo": train_ppo.main,
        "calibrate": calibration.main,
        "eval": _cmd_eval,
    }
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: orbit-wars <command> [args...]\n")
        print("Commands:")
        print("  sim-bench   Benchmark GPU/CPU batched simulator throughput")
        print("  extract     Filter Kaggle replays via Bradley-Terry & extract BC shards")
        print("  train-bc    Train OrbitNet via multi-GPU Behavior Cloning")
        print("  train-ppo   Fine-tune OrbitNet via self-play PPO with value warmup")
        print("  calibrate   Bake count_bias or sweep (count_bias, size_bias) head-to-head")
        print("  eval        Run GPU-batched 2p/4p head-to-head matches")
        return
    cmd = argv[0]
    if cmd not in commands:
        raise SystemExit(f"Unknown command {cmd!r}. Expected one of: {', '.join(commands)}")
    commands[cmd](argv[1:])


if __name__ == "__main__":
    main()
