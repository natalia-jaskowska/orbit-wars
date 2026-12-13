"""Per-day Bradley-Terry team strength reconstruction from Kaggle Orbit Wars replay outcomes.

Replays record ``TeamNames`` and ``rewards`` without live scores or submission IDs.
Because the competition ladder strengthens continuously over time, we compute rolling-window
Bradley-Terry MLE ratings separately per ``(day, format)`` and convert each day's field into
comparable per-day percentiles in ``[0, 1]``.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

_TM = re.compile(r'"TeamNames"\s*:\s*(\[.*?\])', re.S)
_RW = re.compile(r'"rewards"\s*:\s*(\[[^\]]*\])')


def episode_files(episodes_dir: str) -> list[str]:
    """Return numeric-named episode JSON files sorted by ascending episode ID."""
    return sorted(
        [
            f
            for f in glob.glob(os.path.join(episodes_dir, "*.json"))
            if os.path.basename(f)[:-5].isdigit()
        ],
        key=lambda f: int(os.path.basename(f)[:-5]),
    )


def assign_days(files: list[str], manifest_path: str) -> tuple[dict[str, int], list[str]]:
    """Map episode paths to chronological ``day_index`` using per-day episode counts in ``manifest_path``."""
    with open(manifest_path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("episode_count")]
    date_of: dict[str, str] = {}
    used_dates: list[str] = []
    i = len(files)
    for r in reversed(rows):
        if i <= 0:
            break
        c = int(r["episode_count"])
        for f in files[max(0, i - c) : i]:
            date_of[f] = r["date"]
        used_dates.append(r["date"])
        i -= c
    dates = list(reversed(used_dates))
    idx_of_date = {d: k for k, d in enumerate(dates)}
    day_of = {f: idx_of_date[d] for f, d in date_of.items()}
    return day_of, dates


def parse_outcome(path: str) -> tuple[list[str], list[float | None]] | None:
    """Fast partial header parse returning ``(teams, rewards)`` or ``None``."""
    try:
        with open(path, encoding="utf-8") as fh:
            txt = fh.read(400_000)
    except OSError:
        return None
    tm = _TM.search(txt)
    rw = _RW.search(txt)
    if not tm or not rw:
        return None
    try:
        teams = json.loads(tm.group(1))
        rewards = json.loads(rw.group(1))
    except json.JSONDecodeError:
        return None
    if len(teams) != len(rewards) or len(teams) < 2:
        return None
    return teams, rewards


def bradley_terry(
    comparisons: list[tuple[str, str]],
    reg: float = 1.0,
    iters: int = 300,
) -> dict[str, float]:
    """Bradley-Terry MLE via MM iteration with weak anchor regularization."""
    teams = sorted({t for pair in comparisons for t in pair})
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    if n == 0:
        return {}
    wins = [0.0] * n
    gij: dict[tuple[int, int], float] = defaultdict(float)
    for w, loser in comparisons:
        wins[idx[w]] += 1.0
        a, b = idx[w], idx[loser]
        gij[(min(a, b), max(a, b))] += 1.0
    p = [1.0] * n
    for _ in range(iters):
        denom = [reg / (p[i] + 1.0) for i in range(n)]
        for (i, j), c in gij.items():
            s = c / (p[i] + p[j])
            denom[i] += s
            denom[j] += s
        newp = [(wins[i] + 0.5 * reg) / denom[i] if denom[i] > 0 else p[i] for i in range(n)]
        gm = math.exp(sum(math.log(x) for x in newp) / n)
        p = [x / gm for x in newp]
    return {teams[i]: math.log(p[i]) for i in range(n)}


def _comparisons(day_of: dict[str, int]):
    comps: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    games: dict[tuple[int, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for f, d in day_of.items():
        pr = parse_outcome(f)
        if not pr:
            continue
        teams, rewards = pr
        fmt = len(teams)
        for t in teams:
            games[(d, fmt)][t] += 1
        for i in range(fmt):
            for j in range(fmt):
                if rewards[i] is not None and rewards[j] is not None and rewards[i] > rewards[j]:
                    comps[(d, fmt)].append((teams[i], teams[j]))
    return comps, games


def rankings(
    day_of: dict[str, int],
    dates: list[str],
    window: int = 3,
    min_games: int = 8,
) -> tuple[dict[tuple[int, int], list[str]], dict[tuple[int, int], int]]:
    """Compute per-``(day_index, format)`` team rankings over a trailing ``window``-day window."""
    comps, games = _comparisons(day_of)
    formats = sorted({fmt for (_, fmt) in comps})
    ranking: dict[tuple[int, int], list[str]] = {}
    field: dict[tuple[int, int], int] = {}
    for d in range(len(dates)):
        for fmt in formats:
            win_comps: list[tuple[str, str]] = []
            win_games: dict[str, int] = defaultdict(int)
            for dd in range(max(0, d - window + 1), d + 1):
                win_comps += comps.get((dd, fmt), [])
                for t, n in games.get((dd, fmt), {}).items():
                    win_games[t] += n
            if not win_comps:
                continue
            rating = bradley_terry(win_comps)
            ranked = sorted(
                [t for t in rating if win_games[t] >= min_games], key=lambda t: -rating[t]
            )
            if ranked:
                ranking[(d, fmt)] = ranked
                field[(d, fmt)] = len(ranked)
    return ranking, field


def keep_topn(
    ranking: dict[tuple[int, int], list[str]],
    n_today: int = 16,
    n_span: int = 21,
) -> dict[tuple[int, int, str], float]:
    """Recency-tilted top-N ramp: keep ``n_today`` teams on the latest day, tapering to 1 at ``n_span`` days."""
    if not ranking:
        return {}
    max_d = max(d for (d, _) in ranking)
    slope = (n_today - 1) / (n_span - 1) if n_span > 1 else 0.0
    keep: dict[tuple[int, int, str], float] = {}
    for (d, fmt), teams in ranking.items():
        n = round(n_today - slope * (max_d - d))
        if n < 1:
            continue
        m = len(teams)
        for k, t in enumerate(teams[:n]):
            keep[(d, fmt, t)] = 1.0 if m == 1 else 1.0 - k / (m - 1)
    return keep
