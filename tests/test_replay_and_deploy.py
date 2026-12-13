"""Tests for Bradley-Terry replay ratings, fleet tracking, CPU deployment agent, and packaging."""

from __future__ import annotations

import tarfile
from pathlib import Path

import torch

from orbit_wars.agents.cpu_agent import OrbitNetCPUAgent, build_state_from_obs
from orbit_wars.deploy.submission_main import build_dispatch_agent
from orbit_wars.model.orbitnet import OrbitNet, OrbitNetConfig
from orbit_wars.sim.config import GameConfig
from orbit_wars.sim.generate_fast import reset_batch_fast
from orbit_wars.training.extract_replays import fleet_targets
from orbit_wars.training.replay_ladder import bradley_terry, keep_topn


def _tiny_orbitnet() -> OrbitNet:
    return OrbitNet(
        OrbitNetConfig(
            d_model=32,
            d_edge=16,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            d_size=16,
            n_size_layers=1,
            n_size_heads=2,
            d_size_ff=32,
            kmax=4,
            size_enc_chans=(8,),
            edge_time_enc_chans=(8,),
            node_time_enc_chans=(8,),
        )
    )


def test_bradley_terry_and_keep_topn():
    comps = [("strong", "mid")] * 10 + [("mid", "weak")] * 10 + [("strong", "weak")] * 10
    ratings = bradley_terry(comps)
    assert ratings["strong"] > ratings["mid"] > ratings["weak"]

    ranking = {
        (0, 2): ["a", "b", "c", "d"],
        (1, 2): ["a", "b", "c", "d"],
        (2, 2): ["a", "b", "c", "d"],
    }
    keep = keep_topn(ranking, n_today=3, n_span=3)
    assert (2, 2, "a") in keep and (2, 2, "c") in keep and (2, 2, "d") not in keep
    assert (0, 2, "a") in keep and (0, 2, "b") not in keep


def test_fleet_target_reconstruction():
    planets = [
        [0, 0, 20.0, 20.0, 2.0, 30, 3],
        [1, 1, 80.0, 80.0, 2.0, 10, 2],
    ]
    steps = [
        [{"observation": {"player": 0, "planets": planets, "fleets": []}}],
        [{"observation": {"player": 0, "planets": planets, "fleets": [[7, 0, 40.0, 40.0, 0.8, 0, 12]]}}],
        [{"observation": {"player": 0, "planets": planets, "fleets": [[7, 0, 78.5, 79.0, 0.8, 0, 12]]}}],
        [{"observation": {"player": 0, "planets": planets, "fleets": []}}],
    ]
    targets = fleet_targets(steps, slot=0)
    assert targets == {1: [(0, 1, 12)]}


def test_cpu_agent_and_dual_format_dispatch(tmp_path: Path):
    st2 = reset_batch_fast(1, GameConfig(n_players=2), device="cpu", seed=3)
    st4 = reset_batch_fast(1, GameConfig(n_players=4), device="cpu", seed=4)
    obs2 = st2.to_obs(0, player=0)
    obs4 = st4.to_obs(0, player=0)

    rebuilt = build_state_from_obs(obs2, turn=0, n_players=2, device="cpu")
    assert int(rebuilt.p_alive.sum()) == len(obs2["planets"])

    net = _tiny_orbitnet()
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": net.state_dict(), "model_config": net.cfg.to_dict()}, ckpt)

    a2 = OrbitNetCPUAgent(checkpoint=ckpt, n_players=2, count_bias=1.0, size_bias=-0.5)
    a4 = OrbitNetCPUAgent(checkpoint=ckpt, n_players=4, count_bias=0.5, size_bias=-1.0)
    dispatch_2p = build_dispatch_agent(tmp_path, cfg={"torch_threads": 1}, agent_2p=a2, agent_4p=a4, timed=False)
    dispatch_4p = build_dispatch_agent(tmp_path, cfg={"torch_threads": 1}, agent_2p=a2, agent_4p=a4, timed=False)

    moves2 = dispatch_2p(obs2)
    moves4 = dispatch_4p(obs4)
    assert isinstance(moves2, list)
    assert isinstance(moves4, list)


def test_package_submission_roundtrip(tmp_path: Path):
    import importlib.util

    script_path = Path("scripts/package_submission.py").resolve()
    spec = importlib.util.spec_from_file_location("package_submission", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    net = _tiny_orbitnet()
    ckpt = tmp_path / "model.pt"
    torch.save({"model": net.state_dict(), "model_config": net.cfg.to_dict()}, ckpt)
    out_tar = tmp_path / "submission.tar.gz"

    mod.package_submission(
        ckpt,
        ckpt,
        out_tar,
        count_bias_2p=1.73,
        size_bias_2p=-1.01,
        count_bias_4p=0.68,
        size_bias_4p=-1.33,
    )
    assert out_tar.is_file()
    with tarfile.open(out_tar, "r:gz") as tar:
        names = set(tar.getnames())
    assert "main.py" in names
    assert "deploy.json" in names
    assert "model_2p.pt" in names
    assert "model_4p.pt" in names
    assert "orbit_wars/__init__.py" in names
