"""GPU-batched head-to-head arena for evaluating OrbitNet checkpoints and calibration sweeps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter

import torch

from orbit_wars.agents.gpu_agent import BatchedAgent
from orbit_wars.sim.config import DEFAULT_EPISODE_STEPS, GameConfig
from orbit_wars.sim.env import BatchedOrbitWars, BEnv
from orbit_wars.sim.step import Moves


def merge_moves(moves_list: list[Moves]) -> Moves:
    """Concatenate per-player :class:`Moves` in player-ascending order."""
    if not moves_list:
        raise ValueError("merge_moves: empty moves_list")

    def cat(attr: str) -> torch.Tensor:
        return torch.cat([getattr(m, attr) for m in moves_list], dim=1)

    return Moves(cat("src_slot"), cat("angle"), cat("ships"), cat("player"))


@dataclass
class RunTiming:
    """Accumulates per-agent and simulator throughput during batched evaluation."""

    env_s: float = 0.0
    env_steps: int = 0
    agent_s: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    agent_steps: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    agents: list = field(default_factory=list)
    labels: list[str] = field(default_factory=list)

    def add_agent(self, agent, dt: float, n: int) -> None:
        self.agent_s[id(agent)] += dt
        self.agent_steps[id(agent)] += n

    def add_env(self, dt: float, n: int) -> None:
        self.env_s += dt
        self.env_steps += n

    def label(self, agents: list, labels: list[str]) -> None:
        self.agents = list(agents)
        self.labels = list(labels)

    def format(self, scale: int = 1) -> str:
        hdr = f"{'component':<22}{'steps':>13}{'ms/step':>10}{'steps/s':>13}"
        rows = [hdr, "-" * len(hdr)]

        def row(name: str, steps: int, secs: float) -> str:
            ms = secs / steps * 1e3 if steps else 0.0
            sps = steps / secs * scale if secs else 0.0
            return f"{name:<22}{steps * scale:>13}{ms:>10.4f}{sps:>13.0f}"

        for agent, lab in zip(self.agents, self.labels, strict=True):
            rows.append(row(lab, self.agent_steps.get(id(agent), 0), self.agent_s.get(id(agent), 0.0)))
        rows.append(row("env.step", self.env_steps, self.env_s))
        return "\n".join(rows)


@torch.no_grad()
def run_batch(
    entries: list[tuple[BatchedAgent, object]],
    seeds,
    cfg: GameConfig,
    device: str | torch.device,
    timing: RunTiming | None = None,
    gen_kind: str = "fast",
) -> torch.Tensor:
    """Run one lockstep batch of games to completion and return terminal ship scores ``[B, n]``."""
    env = BatchedOrbitWars(seeds, cfg, device, kind=gen_kind)
    st = env.st
    B, n = st.B, cfg.n_players
    for agent, _ in entries:
        agent.reset()

    prof = timing is not None
    cuda = st.device.type == "cuda"

    def tick() -> float:
        if cuda:
            torch.cuda.synchronize(st.device)
        return perf_counter()

    final = torch.zeros((B, n), dtype=torch.int64, device=st.device)
    captured = torch.zeros(B, dtype=torch.bool, device=st.device)
    while not bool(env.done.all()):
        mvs = []
        for agent, players in entries:
            t0 = tick() if prof else 0.0
            m = agent.bact(st, players)
            if prof and timing is not None:
                timing.add_agent(agent, tick() - t0, B)
            mvs.append(m)
        moves = merge_moves(mvs)
        t0 = tick() if prof else 0.0
        env.step(moves)
        if prof and timing is not None:
            timing.add_env(tick() - t0, B)
        newly = env.done & ~captured
        if bool(newly.any()):
            final = torch.where(newly[:, None], st.scores(), final)
            captured = captured | newly
    return final


@torch.no_grad()
def run_rolling(
    env: BEnv,
    competitors: list[BatchedAgent],
    total_games: int,
    on_result,
    timing: RunTiming | None = None,
    rotate: bool = True,
) -> None:
    """Play ``total_games`` keeping all ``env.B`` GPU lanes saturated via rolling auto-reset."""
    if not env.track_final:
        raise ValueError("run_rolling requires BEnv(..., track_final=True)")
    dev = env.device
    B = env.B
    n = len(competitors)
    st = env.reset()
    for a in competitors:
        a.reset()
    lane_shift = (
        torch.arange(B, device=dev) % n if rotate else torch.zeros(B, dtype=torch.int64, device=dev)
    )
    next_idx = B
    finished = 0

    prof = timing is not None
    cuda = dev.type == "cuda"

    def tick() -> float:
        if cuda:
            torch.cuda.synchronize(dev)
        return perf_counter()

    while finished < total_games:
        mvs = []
        for c, agent in enumerate(competitors):
            players = (c + lane_shift) % n
            t0 = tick() if prof else 0.0
            m = agent.bact(st, players)
            if prof and timing is not None:
                timing.add_agent(agent, tick() - t0, B)
            mvs.append(m)
        moves = merge_moves(mvs)
        t0 = tick() if prof else 0.0
        st, _, done, info = env.step(moves)
        if prof and timing is not None:
            timing.add_env(tick() - t0, B)

        if bool(done.any()):
            lanes = done.nonzero(as_tuple=True)[0]
            rows = info["final"][lanes].cpu().tolist()
            shifts = lane_shift[lanes].cpu().tolist()
            for row, shift in zip(rows, shifts, strict=True):
                if finished >= total_games:
                    break
                on_result(row, shift)
                finished += 1
            if rotate:
                k = lanes.numel()
                lane_shift[lanes] = torch.arange(next_idx, next_idx + k, device=dev) % n
                next_idx += k
            for agent in competitors:
                agent.reset(mask=lanes)


def evaluate_matchup(
    competitors: list[BatchedAgent],
    games: int,
    *,
    seed: int = 0,
    batch_size: int = 512,
    device: str | torch.device = "cuda",
    episode_steps: int = DEFAULT_EPISODE_STEPS,
    timing: RunTiming | None = None,
) -> list[dict[str, float]]:
    """Run ``games`` position-rotated matches between 2 or 4 :class:`BatchedAgent` competitors."""
    n = len(competitors)
    if n not in (2, 4):
        raise ValueError(f"Expected 2 or 4 competitors, got {n}")
    stats = [{"win": 0, "tie": 0, "loss": 0, "score": 0.0} for _ in range(n)]
    if games <= 0:
        return stats

    def record(scores: list[int], shift: int) -> None:
        top = max(scores)
        winners = [s for s in range(n) if scores[s] == top and top > 0]
        for s in range(n):
            c = (s - shift) % n
            stats[c]["score"] += scores[s]
            if s in winners:
                stats[c]["win" if len(winners) == 1 else "tie"] += 1
            else:
                stats[c]["loss"] += 1

    bsz = min(batch_size, games)
    env = BEnv(
        batch_size=bsz,
        n_players=n,
        device=device,
        episode_steps=episode_steps,
        init_batch_size=max(4 * bsz, bsz),
        seed=seed,
        track_final=True,
    )
    run_rolling(env, competitors, games, record, timing=timing, rotate=True)
    return stats
