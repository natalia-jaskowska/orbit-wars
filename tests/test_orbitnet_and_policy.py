"""Unit tests for OrbitNet architecture, relative featurization, multi-launch policy, and calibration."""

from __future__ import annotations

import torch

from orbit_wars.model import features as feat
from orbit_wars.model import policy
from orbit_wars.model.constants import (
    N_CONTEXT_FEATS,
    N_EDGE_TIME_FEATS,
    N_ENTITY_FEATS,
    N_NODE_TIME_FEATS,
    N_RL,
    N_SIZE_BUCKETS,
    N_SIZE_FEATS,
    N_TIME_BUCKETS,
)
from orbit_wars.model.orbitnet import OrbitNet, OrbitNetConfig
from orbit_wars.sim.config import GameConfig
from orbit_wars.sim.generate_fast import reset_batch_fast
from orbit_wars.training.calibration import bake_count_bias
from orbit_wars.training.ppo import compute_gae


def _tiny_config() -> OrbitNetConfig:
    return OrbitNetConfig(
        d_model=32,
        d_edge=16,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        d_size=16,
        n_size_layers=1,
        n_size_heads=2,
        d_size_ff=32,
        kmax=6,
        size_enc_chans=(8, 8),
        edge_time_enc_chans=(8,),
        node_time_enc_chans=(8,),
    )


def test_default_orbitnet_parameter_count():
    cfg = OrbitNetConfig.from_json("configs/orbitnet.json")
    model = OrbitNet(cfg)
    params_m = model.num_parameters() / 1e6
    assert 13.0 < params_m < 14.0


def test_featurize_orbitnet_policy_and_ppo_terms():
    cfg = GameConfig(n_players=2)
    st = reset_batch_fast(2, cfg, device="cpu", seed=11)
    players = torch.tensor([0, 1], dtype=torch.int64)

    timepack, grid, alive, traj = feat.featurize_shared(st)
    ctx, ent, ntg, etg = feat.featurize_player(st, players, timepack)

    assert ctx.shape == (2, N_CONTEXT_FEATS)
    assert ent.shape == (2, N_RL, N_ENTITY_FEATS)
    assert ntg.shape == (2, N_RL, N_TIME_BUCKETS, N_NODE_TIME_FEATS)
    assert etg.shape == (2, N_RL, N_RL, N_TIME_BUCKETS, N_EDGE_TIME_FEATS)
    assert grid.shape == (2, N_RL, N_RL, N_SIZE_BUCKETS, N_SIZE_FEATS)
    assert alive.shape == (2, N_RL)
    assert torch.isfinite(ctx).all() and torch.isfinite(ent).all() and torch.isfinite(grid).all()

    net = OrbitNet(_tiny_config())
    val, edge_logit, edge_emb, _, count_logit = net(ctx, ent, ntg, etg, grid, alive)
    assert val.shape == (2,)
    assert edge_logit.shape == (2, N_RL, N_RL)
    assert edge_emb.shape == (2, N_RL, N_RL, net.cfg.d_edge)
    assert count_logit.shape == (2, net.cfg.kmax + 1)

    legal = policy.legal_edges(grid, st, players)
    samp = policy.sample_action(
        edge_logit,
        edge_emb,
        net.size_head,
        count_logit,
        legal,
        st,
        grid,
        kmax=net.cfg.kmax,
        greedy=True,
        count_bias=2.0,
        size_bias=-1.0,
    )
    moves = policy.decode_moves(st, players, samp["chosen"], samp["size"], grid, traj)
    assert moves.src_slot.shape == (2, net.cfg.kmax)

    pg, ent_m, kl, cf = policy.ppo_terms(
        edge_logit,
        edge_emb,
        net.size_head,
        count_logit,
        legal,
        samp["chosen"],
        samp["size_idx"],
        samp["cand_feats"],
        samp["size_mask"],
        samp["count"],
        samp["logp"],
        torch.tensor([1.0, -1.0]),
        clip=0.2,
    )
    assert torch.isfinite(pg) and torch.isfinite(ent_m)
    assert kl.item() >= -1e-6 and 0.0 <= cf.item() <= 1.0


def test_bake_count_bias_and_gae(tmp_path):
    net = OrbitNet(_tiny_config())
    src = tmp_path / "base.pt"
    dst = tmp_path / "biased.pt"
    torch.save({"model": net.state_dict(), "model_config": net.cfg.to_dict()}, src)

    orig_bias = net.count_head[-1].bias.detach().clone()
    bake_count_bias(src, dst, count_bias=1.73)
    ck = torch.load(dst, map_location="cpu", weights_only=False)
    new_bias = ck["model"]["count_head.2.bias"]
    assert torch.allclose(new_bias[0], orig_bias[0])
    assert torch.allclose(new_bias[1:], orig_bias[1:] + 1.73)

    rew = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    val = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    done = torch.tensor([[False, True], [True, False]])
    adv, ret = compute_gae(rew, val, done, gamma=0.99, lam=0.95, last_value=torch.tensor([0.2, 0.2]))
    assert adv.shape == (2, 2) and ret.shape == (2, 2)
    assert torch.isfinite(adv).all()
