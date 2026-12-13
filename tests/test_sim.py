"""Tests for the batched Orbit Wars simulator, fleet growth, combat, and arena runners."""

from __future__ import annotations

import torch

from orbit_wars.agents.baselines import LeadBaseline, NearestBaseline
from orbit_wars.eval.arena import evaluate_matchup
from orbit_wars.sim.config import GameConfig
from orbit_wars.sim.env import BEnv
from orbit_wars.sim.generate_fast import reset_batch_fast
from orbit_wars.sim.state import BatchState
from orbit_wars.sim.step import Moves, _combat, step


def test_fast_board_generation_2p_and_4p():
    for n_players in (2, 4):
        cfg = GameConfig(n_players=n_players)
        st = reset_batch_fast(4, cfg, device="cpu", seed=42)
        assert st.B == 4
        assert st.n_players == n_players
        for b in range(4):
            n_alive = int(st.p_alive[b].sum())
            assert 20 <= n_alive <= 44
            owners = set(st.p_owner[b, st.p_alive[b]].tolist())
            for p in range(n_players):
                assert p in owners


def test_combat_resolution_flip_reinforce_and_tie():
    cfg = GameConfig(n_players=4)
    st = BatchState.empty(1, cfg, torch.device("cpu"))
    st.p_alive[0, :3] = True
    st.p_owner[0, :3] = torch.tensor([0, 1, -1])
    st.p_ships[0, :3] = torch.tensor([10, 10, 10])

    combat = torch.zeros((1, st.p_alive.shape[1], 4), dtype=torch.int64)
    # Planet 0 (owner 0, 10 ships): reinforced by player 0 (+5) -> 15
    combat[0, 0, 0] = 5
    # Planet 1 (owner 1, 10 ships): attacked by player 0 (20) vs player 2 (6) -> 14 survivor -> flips to owner 0 with 4 ships
    combat[0, 1, 0] = 20
    combat[0, 1, 2] = 6
    # Planet 2 (neutral, 10 ships): exact top tie (15 vs 15) -> 0 survivors, stays neutral with 10
    combat[0, 2, 0] = 15
    combat[0, 2, 1] = 15

    _combat(st, combat)
    assert int(st.p_owner[0, 0]) == 0 and int(st.p_ships[0, 0]) == 15
    assert int(st.p_owner[0, 1]) == 0 and int(st.p_ships[0, 1]) == 4
    assert int(st.p_owner[0, 2]) == -1 and int(st.p_ships[0, 2]) == 10


def test_dynamic_fleet_buffer_growth():
    cfg = GameConfig(n_players=2, f_max_init=2)
    st = reset_batch_fast(1, cfg, device="cpu", seed=7)
    p0_slot = int(((st.p_owner[0] == 0) & st.p_alive[0]).nonzero()[0, 0])
    st.p_ships[0, p0_slot] = 50

    # Launch 5 fleets at once from a capacity-2 fleet buffer
    mv = Moves(
        src_slot=torch.full((1, 5), p0_slot, dtype=torch.int64),
        angle=torch.linspace(0.0, 1.0, 5, dtype=torch.float64)[None, :],
        ships=torch.ones((1, 5), dtype=torch.int64),
        player=torch.zeros((1, 5), dtype=torch.int64),
    )
    step(st, mv)
    assert st.f_alive.shape[1] >= 5
    assert not bool(st.fleet_overflow.any())


def test_benv_rolling_auto_reset_and_arena():
    env = BEnv(batch_size=2, n_players=2, device="cpu", init_batch_size=4, episode_steps=12, seed=0, track_final=True)
    st = env.reset()
    empty_mv = Moves(
        torch.full((2, 0), -1, dtype=torch.int64),
        torch.zeros((2, 0), dtype=torch.float64),
        torch.zeros((2, 0), dtype=torch.int64),
        torch.zeros((2, 0), dtype=torch.int64),
    )
    saw_done = False
    for _ in range(15):
        st, _rew, done, info = env.step(empty_mv)
        if bool(done.any()):
            saw_done = True
            assert info["final"] is not None
            assert int(st.step[done][0]) == 0
            break
    assert saw_done

    stats = evaluate_matchup(
        [LeadBaseline(), NearestBaseline()],
        games=4,
        seed=1,
        batch_size=2,
        device="cpu",
        episode_steps=25,
    )
    assert sum(s["win"] + s["tie"] + s["loss"] for s in stats) == 8
