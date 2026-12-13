"""Deployment calibration utilities: bake ``count_bias`` into OrbitNet checkpoints and evaluate ``(count_bias, size_bias)`` grids."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from orbit_wars.agents.cpu_agent import load_orbitnet
from orbit_wars.agents.gpu_agent import OrbitNetGPUAgent
from orbit_wars.eval.arena import evaluate_matchup


def bake_count_bias(src: str | Path, dst: str | Path, count_bias: float) -> Path:
    """Add ``count_bias`` to non-zero launch count logits ``count_head[-1].bias[1:]`` and save."""
    model = load_orbitnet(src, device="cpu")
    with torch.no_grad():
        model.count_head[-1].bias[1:] += float(count_bias)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.cfg.to_dict(),
            "count_bias_baked": float(count_bias),
        },
        dst_path,
    )
    return dst_path


def evaluate_calibration_grid(
    candidate_ckpt: str | Path,
    baseline_ckpt: str | Path,
    count_biases: list[float],
    size_biases: list[float],
    *,
    n_players: int = 2,
    games: int = 256,
    batch_size: int = 256,
    device: str = "cuda",
    seed: int = 0,
    baseline_count_bias: float = 0.0,
    baseline_size_bias: float = 0.0,
) -> list[dict[str, float]]:
    """Run paired head-to-head matches over a grid of ``(count_bias, size_bias)`` values."""
    base_model = load_orbitnet(baseline_ckpt, device=device)
    cand_model = load_orbitnet(candidate_ckpt, device=device)
    opponents = [
        OrbitNetGPUAgent(
            model=base_model,
            device=device,
            count_bias=baseline_count_bias,
            size_bias=baseline_size_bias,
        )
        for _ in range(n_players - 1)
    ]
    results: list[dict[str, float]] = []
    for cb in count_biases:
        for sb in size_biases:
            cand = OrbitNetGPUAgent(model=cand_model, device=device, count_bias=cb, size_bias=sb)
            stats = evaluate_matchup(
                [cand, *opponents],
                games=games,
                seed=seed,
                batch_size=batch_size,
                device=device,
            )
            me = stats[0]
            win_rate = me["win"] / max(games, 1)
            results.append(
                {
                    "count_bias": float(cb),
                    "size_bias": float(sb),
                    "win_rate": win_rate,
                    "avg_score": me["score"] / max(games, 1),
                }
            )
    results.sort(key=lambda r: -r["win_rate"])
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Bake count_bias or sweep calibration biases.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bake = sub.add_parser("bake", help="Bake count_bias directly into a checkpoint.")
    p_bake.add_argument("--src", required=True)
    p_bake.add_argument("--dst", required=True)
    p_bake.add_argument("--count-bias", type=float, required=True)

    p_sweep = sub.add_parser("sweep", help="Evaluate a grid of (count_bias, size_bias) head-to-head.")
    p_sweep.add_argument("--candidate", required=True)
    p_sweep.add_argument("--baseline", required=True)
    p_sweep.add_argument("--count-biases", nargs="+", type=float, required=True)
    p_sweep.add_argument("--size-biases", nargs="+", type=float, default=[0.0])
    p_sweep.add_argument("--players", type=int, choices=[2, 4], default=2)
    p_sweep.add_argument("--games", type=int, default=256)
    p_sweep.add_argument("--batch-size", type=int, default=256)
    p_sweep.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_sweep.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    if args.cmd == "bake":
        out = bake_count_bias(args.src, args.dst, args.count_bias)
        print(f"Baked count_bias={args.count_bias:+.3f} -> {out}")
    else:
        rows = evaluate_calibration_grid(
            args.candidate,
            args.baseline,
            args.count_biases,
            args.size_biases,
            n_players=args.players,
            games=args.games,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
        )
        print(f"{'count_bias':>10}  {'size_bias':>10}  {'win_rate':>9}  {'avg_score':>10}")
        for r in rows:
            print(
                f"{r['count_bias']:+10.2f}  {r['size_bias']:+10.2f}  "
                f"{100 * r['win_rate']:8.2f}%  {r['avg_score']:10.1f}"
            )


if __name__ == "__main__":
    main()
