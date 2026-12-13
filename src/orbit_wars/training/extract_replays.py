"""Extract behavior-cloning training shards from Kaggle Orbit Wars episode dumps.

For each strong slot selected by per-day Bradley-Terry rankings (:mod:`replay_ladder`),
pairs each turn's ``action[t]`` with its **pre-action** ``obs[t - 1]`` and recovers
ground-truth target planets by tracking every launched fleet from spawn to landing
(:func:`fleet_targets`), avoiding noisy angle-matching.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from functools import partial
from multiprocessing import Pool

from . import replay_ladder as rl_ladder


def fleet_targets(steps: list, slot: int, land_dist: float = 6.0) -> dict[int, list[tuple[int, int, int]]]:
    """Recover ground-truth launch targets ``{action_turn: [(from_pid, to_pid, ships), ...]}`` by fleet tracking."""
    out: dict[int, list[tuple[int, int, int]]] = {}
    seen: dict[int, list] = {}
    for t in range(len(steps)):
        obs = steps[t][slot].get("observation") if slot < len(steps[t]) else None
        if obs is None:
            continue
        me = int(obs.get("player", slot))
        cur = {f[0]: f for f in obs.get("fleets", []) if f[1] == me}
        for fid, f in cur.items():
            if fid not in seen:
                seen[fid] = [t, int(f[5]), int(f[6]), (f[2], f[3])]
            else:
                seen[fid][3] = (f[2], f[3])
        for fid in [i for i in seen if i not in cur]:
            ft, frm, sh, (lx, ly) = seen.pop(fid)
            pls = steps[t - 1][slot]["observation"]["planets"] if t > 0 else obs["planets"]
            if not pls:
                continue
            tgt = min(pls, key=lambda p: (p[2] - lx) ** 2 + (p[3] - ly) ** 2)
            if math.hypot(tgt[2] - lx, tgt[3] - ly) < land_dist:
                out.setdefault(ft, []).append((frm, int(tgt[0]), sh))
    return out


def process_episode(
    path: str,
    keep: dict[tuple[int, int, str], float],
    day_of: dict[str, int],
    won_only: bool,
    exclude: set[str],
) -> tuple[list[dict], int]:
    """Extract per-turn BC samples from a single Kaggle episode JSON file."""
    day = day_of.get(path)
    if day is None:
        return [], 0
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        teams = d["info"]["TeamNames"]
        rewards = d.get("rewards", [])
        steps = d["steps"]
    except (OSError, KeyError, json.JSONDecodeError):
        return [], 0

    n = len(teams)
    out: list[dict] = []
    n_slots = 0
    for slot, team in enumerate(teams):
        if team in exclude:
            continue
        score = keep.get((day, n, team))
        if score is None:
            continue
        if won_only and (slot >= len(rewards) or rewards[slot] != 1):
            continue
        n_slots += 1
        won = int(slot < len(rewards) and rewards[slot] == 1)
        ftgt = fleet_targets(steps, slot)
        for t in range(1, len(steps)):
            if slot >= len(steps[t]):
                continue
            obs = steps[t - 1][slot].get("observation")
            action = steps[t][slot].get("action")
            if obs is None:
                continue
            out.append(
                {
                    "obs": obs,
                    "action": action,
                    "launches": ftgt.get(t, []),
                    "score": score,
                    "won": won,
                    "player": int(obs.get("player", slot)),
                    "turn": t - 1,
                    "n_players": n,
                }
            )
    return out, n_slots


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Extract behavior-cloning shards from Kaggle Orbit Wars episode dumps."
    )
    ap.add_argument("--episodes-dir", required=True, help="Directory of episode JSON files.")
    ap.add_argument("--manifest", required=True, help="CSV manifest mapping dates to episode_count.")
    ap.add_argument("--out", required=True, help="Output directory for pickled BC shards.")
    ap.add_argument("--n-today", type=int, default=16, help="Top-N teams kept on the most recent day.")
    ap.add_argument("--n-span", type=int, default=21, help="Days over which top-N tapers to 1.")
    ap.add_argument("--window", type=int, default=3, help="Trailing rolling window (days) for BT ratings.")
    ap.add_argument("--min-games", type=int, default=8, help="Minimum games in window to rate a team.")
    ap.add_argument("--won-only", action="store_true", help="Keep only winning slots.")
    ap.add_argument("--exclude", default="", help="Comma-separated team names to exclude.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel CPU worker processes.")
    ap.add_argument("--shard-size", type=int, default=20_000, help="Samples per output shard.")
    ap.add_argument("--max-episodes", type=int, default=0, help="Limit total episodes (0 = all).")
    args = ap.parse_args(argv)

    exclude = {t.strip() for t in args.exclude.split(",") if t.strip()}
    files = rl_ladder.episode_files(args.episodes_dir)
    day_of, dates = rl_ladder.assign_days(files, args.manifest)
    files = [f for f in files if f in day_of]
    if args.max_episodes:
        files = files[: args.max_episodes]
        day_of = {f: day_of[f] for f in files}
    if not files:
        raise SystemExit("No episode files matched the manifest.")

    print(
        f"Reconstructing per-day Bradley-Terry ladder over {len(dates)} days "
        f"({dates[0]}..{dates[-1]}), window={args.window}, min_games={args.min_games}...",
        flush=True,
    )
    ranking, _ = rl_ladder.rankings(day_of, dates, args.window, args.min_games)
    keep = rl_ladder.keep_topn(ranking, args.n_today, args.n_span)
    cutoff = len(dates) - args.n_span
    files = [f for f in files if day_of[f] >= cutoff]
    os.makedirs(args.out, exist_ok=True)

    work = partial(
        process_episode,
        keep=keep,
        day_of=day_of,
        won_only=args.won_only,
        exclude=exclude,
    )
    shard: list[dict] = []
    n_turns = n_slots = shard_i = n_done = 0

    with Pool(args.workers) as pool:
        for out, ns in pool.imap_unordered(work, files, chunksize=16):
            n_slots += ns
            n_done += 1
            for s in out:
                shard.append(s)
                n_turns += 1
            if len(shard) >= args.shard_size:
                with open(os.path.join(args.out, f"shard_{shard_i:04d}.pkl"), "wb") as fh:
                    pickle.dump(shard, fh)
                shard_i += 1
                shard = []
            if n_done % 5000 == 0:
                print(
                    f"  {n_done}/{len(files)} episodes | {n_slots} slots | {n_turns} samples",
                    flush=True,
                )
    if shard:
        with open(os.path.join(args.out, f"shard_{shard_i:04d}.pkl"), "wb") as fh:
            pickle.dump(shard, fh)
        shard_i += 1

    print(f"Done: {n_slots} slots, {n_turns} samples, {shard_i} shards -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
