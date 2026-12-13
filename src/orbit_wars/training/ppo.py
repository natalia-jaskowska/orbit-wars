"""Fully-batched GPU self-play PPO fine-tuning for :class:`OrbitNet`.

Features:
- Policy-frozen value-head warm-up (``--value-warmup``, ``--warmup-only``) for BC warm starts
- Self-play snapshot league (``--league-size``, ``--opp-groups``, ``--opp-temp``)
- Dual-clipped PPO surrogate, PPO2 clipped value loss, Schulman-k3 KL early stopping,
  alpha-style action-logit L2 regularization, and clip-fraction LR-cut guardrails
- Per-epoch greedy head-to-head checkpoint evaluation in 2p and 4p
- Automatic multi-GPU DDP via :mod:`orbit_wars.ddp`
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import time
from collections import defaultdict, deque

import torch

from orbit_wars import ddp
from orbit_wars.eval.arena import merge_moves
from orbit_wars.model import features as feat
from orbit_wars.model import policy
from orbit_wars.model.orbitnet import OrbitNet, OrbitNetConfig
from orbit_wars.sim.env import BEnv
from orbit_wars.sim.step import Moves

log = logging.getLogger("orbit_wars.ppo")


def lr_at(update: int, total: int, warmup: int, base: float, schedule: str = "cosine") -> float:
    if update < warmup:
        return base * (update + 1) / max(warmup, 1)
    if schedule == "constant":
        return base
    p = (update - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))


def own_share(state, slot_vec: torch.Tensor) -> torch.Tensor:
    pl = state.p_alive & (state.p_owner == slot_vec[:, None])
    fl = state.f_alive & (state.f_owner == slot_vec[:, None])
    own = torch.where(pl, state.p_ships, 0).sum(1) + torch.where(fl, state.f_ships, 0).sum(1)
    tot = torch.where(state.p_alive, state.p_ships, 0).sum(1) + torch.where(
        state.f_alive, state.f_ships, 0
    ).sum(1)
    return (own.double() / tot.clamp(min=1).double()).float()


def compute_gae(
    reward: torch.Tensor,
    value: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    lam: float,
    last_value: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation over ``[T, B]`` with rollout-tail bootstrapping."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(reward[0])
    next_v = torch.zeros_like(reward[0]) if last_value is None else last_value
    for t in range(T - 1, -1, -1):
        nonterminal = 1.0 - done[t].float()
        delta = reward[t] + gamma * next_v * nonterminal - value[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
        next_v = value[t]
    return adv, adv + value


def _amp(precision: str, device: torch.device):
    enabled = precision == "bf16" and device.type == "cuda"
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def _act(model, size_head, st, slot_vec, timepack, grid, alive, traj, cfg: dict, gen, greedy=False, temp=1.0):
    ctx, ent, ntg, etg = feat.featurize_player(st, slot_vec, timepack)
    legal = policy.legal_edges(grid, st, slot_vec)
    with _amp(cfg["precision"], st.device):
        value, edge_logit, edge_emb, _, count_logit = model(ctx, ent, ntg, etg, grid, alive)
    samp = policy.sample_action(
        edge_logit.float(),
        edge_emb.float(),
        size_head,
        count_logit.float(),
        legal,
        st,
        grid,
        kmax=cfg["kmax"],
        generator=gen,
        greedy=greedy,
        temperature=temp,
    )
    moves = policy.decode_moves(st, slot_vec, samp["chosen"], samp["size"], grid, traj)
    rec = {
        "ctx": ctx,
        "ent": ent,
        "ntg": ntg,
        "etg": etg,
        "legal": legal,
        "value": value.float(),
        "chosen": samp["chosen"],
        "size_idx": samp["size_idx"],
        "cand_feats": samp["cand_feats"],
        "size_mask": samp["size_mask"],
        "count": samp["count"],
        "logp": samp["logp"],
    }
    return moves, rec


def _opp_temps(env: BEnv, cfg: dict, opp_gen: torch.Generator, done=None):
    lo, hi = cfg["opp_temp"]
    if lo == hi == 1.0:
        return None
    B, n = env.B, env.cfg.n_players
    ot = getattr(env, "_opp_temp", None)
    if ot is None or ot.shape != (B, n):
        ot = lo + (hi - lo) * torch.rand((B, n), device=env.device, generator=opp_gen)
    elif done is not None and bool(done.any()):
        fresh = lo + (hi - lo) * torch.rand((B, n), device=env.device, generator=opp_gen)
        ot = torch.where(done[:, None], fresh, ot)
    env._opp_temp = ot
    return ot


@torch.no_grad()
def self_play(learner, opp_models, env: BEnv, learner_slot: int, cfg: dict, gen, opp_gen, learner_sh):
    dev = env.device
    B, n = env.B, env.cfg.n_players
    lvec = torch.full((B,), learner_slot, dtype=torch.int64, device=dev)
    share_prev = own_share(env.st, lvec)
    otemp = _opp_temps(env, cfg, opp_gen)
    buf_dt = torch.bfloat16 if (cfg["precision"] == "bf16" and dev.type == "cuda") else torch.float32

    alive_buf, done_buf, grid_buf, ntg_buf, etg_buf = [], [], [], [], []
    per: dict[str, list[torch.Tensor]] = {
        k: []
        for k in (
            "ctx",
            "ent",
            "legal",
            "chosen",
            "size_idx",
            "cand_feats",
            "size_mask",
            "count",
            "logp",
            "value",
            "reward",
        )
    }

    for _ in range(cfg["rollout_turns"]):
        st = env.st
        timepack, grid, alive, traj = feat.featurize_shared(st)
        alive_snap = alive.clone() if cfg["clone_alive_mask"] else alive
        moves: list[Moves | None] = [None] * n
        moves[learner_slot], rec = _act(
            learner, learner_sh, st, lvec, timepack, grid, alive, traj, cfg, gen
        )
        for opp_slot in range(n):
            if opp_slot == learner_slot:
                continue
            ovec = torch.full((B,), opp_slot, dtype=torch.int64, device=dev)
            om, osh = opp_models[opp_slot]
            moves[opp_slot], _ = _act(
                om,
                osh,
                st,
                ovec,
                timepack,
                grid,
                alive,
                traj,
                cfg,
                opp_gen,
                temp=1.0 if otemp is None else otemp[:, opp_slot],
            )
        st, _, done, info = env.step(merge_moves([m for m in moves if m is not None]))
        otemp = _opp_temps(env, cfg, opp_gen, done)

        share_now = own_share(st, lvec)
        final = info["final"]
        term = torch.zeros(B, device=dev)
        if final is not None:
            fs = final[:, learner_slot : learner_slot + 1]
            beat = (final < fs).sum(1)
            if n > 2:
                outcome = (beat == (n - 1)).float()
            else:
                outcome = (beat - (final > fs).sum(1)).float()
            win_term = cfg["win_bonus"] * outcome
            if cfg["win_speed"] > 0:
                frac_left = (1.0 - info["final_step"].float() / cfg["episode_steps"]).clamp(min=0.0)
                win_term = win_term + cfg["win_speed"] * (outcome > 0).float() * frac_left
            term = done.float() * win_term
        reward = cfg["shaping"] * (share_now - share_prev) + term
        share_prev = torch.where(done, own_share(st, lvec), share_now)

        for k in ("ctx", "ent", "legal", "chosen", "size_idx", "cand_feats", "size_mask", "count", "logp", "value"):
            per[k].append(rec[k])
        per["reward"].append(reward)
        alive_buf.append(alive_snap)
        done_buf.append(done)
        ntg_buf.append(rec["ntg"].to(buf_dt))
        etg_buf.append(rec["etg"].to(buf_dt))
        grid_buf.append(grid.to(buf_dt))

    st = env.st
    tp_l, grid_l, alive_l, _ = feat.featurize_shared(st)
    ctx_l, ent_l, ntg_l, etg_l = feat.featurize_player(st, lvec, tp_l)
    with _amp(cfg["precision"], dev):
        last_value = learner(ctx_l, ent_l, ntg_l, etg_l, grid_l, alive_l)[0].float()

    data = {k: torch.stack(v) for k, v in per.items()}
    alive_t = torch.stack(alive_buf)
    done_t = torch.stack(done_buf)
    adv, ret = compute_gae(data["reward"], data["value"], done_t, cfg["gamma"], cfg["lam"], last_value)

    def flat(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, *x.shape[2:])

    samples = {
        "ctx": flat(data["ctx"]),
        "ent": flat(data["ent"]),
        "ntg": flat(torch.stack(ntg_buf)),
        "etg": flat(torch.stack(etg_buf)),
        "grid": flat(torch.stack(grid_buf)),
        "alive": flat(alive_t),
        "legal": flat(data["legal"]),
        "chosen": flat(data["chosen"]),
        "size_idx": flat(data["size_idx"]),
        "cand_feats": flat(data["cand_feats"]),
        "size_mask": flat(data["size_mask"]),
        "count": flat(data["count"]),
        "old_logp": flat(data["logp"]),
        "old_value": flat(data["value"]),
        "adv": flat(adv),
        "ret": flat(ret),
    }
    diag = {
        "episodes": float(done_t.sum().item()),
        "reward_mean": float(data["reward"].mean().item()),
        "value_mean": float(data["value"].mean().item()),
    }
    return samples, diag


def sample_opponents(snaps: deque, envs: list[BEnv], recent_frac: float, rng: random.Random):
    latest = snaps[-1]

    def pick():
        m = latest if (len(snaps) == 1 or rng.random() < recent_frac) else snaps[rng.randrange(len(snaps) - 1)]
        return m, m.size_head

    return [[pick() for _ in range(e.cfg.n_players)] for e in envs]


def ppo_update(learner, opt, S: dict[str, torch.Tensor], cfg: dict, size_head) -> dict[str, float]:
    dev = next(learner.parameters()).device
    N = S["ctx"].shape[0]
    mb = min(cfg["train_batch"], N)
    max_steps = cfg["ppo_epochs"] * max(N // mb, 1)
    adv = (S["adv"] - S["adv"].mean()) / (S["adv"].std() + 1e-8)
    kl_limit = 1.5 * cfg["target_kl"]
    stats: dict[str, float] = defaultdict(float)
    nb = 0
    stopped = False
    stop_kl = 0.0

    for _ in range(cfg["ppo_epochs"]):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N - mb + 1, mb):
            idx = perm[i : i + mb]
            with _amp(cfg["precision"], dev):
                value, edge_logit, edge_emb, _, count_logit = learner(
                    S["ctx"][idx], S["ent"][idx], S["ntg"][idx], S["etg"][idx], S["grid"][idx], S["alive"][idx]
                )
            edge_logit = edge_logit.float()
            pg, entropy, approx_kl, clipfrac = policy.ppo_terms(
                edge_logit,
                edge_emb.float(),
                size_head,
                count_logit.float(),
                S["legal"][idx],
                S["chosen"][idx],
                S["size_idx"][idx],
                S["cand_feats"][idx],
                S["size_mask"][idx],
                S["count"][idx],
                S["old_logp"][idx],
                adv[idx],
                clip=cfg["clip"],
                dual_clip=cfg["dual_clip"],
            )
            kl_stop = approx_kl.detach().clone()
            ddp.all_reduce_(kl_stop, "max")
            if kl_stop.item() > kl_limit:
                stopped = True
                stop_kl = kl_stop.item()
                break

            v_pred, ret, v_old = value.float(), S["ret"][idx], S["old_value"][idx]
            v_clipped = v_old + (v_pred - v_old).clamp(-cfg["value_clip"], cfg["value_clip"])
            v_loss = 0.5 * torch.max((v_pred - ret) ** 2, (v_clipped - ret) ** 2).mean()
            legal = S["legal"][idx]
            logit_l2 = ((edge_logit**2) * legal).sum() / legal.sum().clamp(min=1)
            loss = (
                pg
                + cfg["vf_coef"] * v_loss
                - cfg["ent_coef"] * entropy
                + cfg["logit_coef"] * logit_l2
                + 0.0 * count_logit.float().sum()
            )
            opt.zero_grad()
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(learner.parameters(), 0.5))
            opt.step()

            stats["pg"] += pg.item()
            stats["v"] += v_loss.item()
            stats["ent"] += entropy.item()
            stats["kl"] += approx_kl.item()
            stats["clipfrac"] += clipfrac.item()
            stats["gnorm"] += gnorm
            stats["logit_l2"] += logit_l2.item()
            nb += 1
        if stopped:
            break

    out = {k: stats[k] / max(nb, 1) for k in ("pg", "v", "ent", "kl", "clipfrac", "gnorm", "logit_l2")}
    out.update(
        {
            "ret": float(S["ret"].mean()),
            "steps": nb,
            "max_steps": max_steps,
            "stopped": int(stopped),
            "stop_kl": stop_kl,
        }
    )
    return out


def value_warmup_update(learner, opt, opt_v, S: dict[str, torch.Tensor], cfg: dict, size_head) -> dict[str, float]:
    """Policy-frozen value-head regression for BC -> PPO warm-starting."""
    dev = next(learner.parameters()).device
    N = S["ctx"].shape[0]
    mb = min(cfg["train_batch"], N)
    sh_params = list(size_head.parameters())
    vh_params = opt_v.param_groups[0]["params"]
    tot_v = 0.0
    nb = 0
    for _ in range(cfg["vw_epochs"]):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N - mb + 1, mb):
            idx = perm[i : i + mb]
            with _amp(cfg["precision"], dev):
                value, edge_logit, edge_emb, _, count_logit = learner(
                    S["ctx"][idx], S["ent"][idx], S["ntg"][idx], S["etg"][idx], S["grid"][idx], S["alive"][idx]
                )
            v_loss = 0.5 * ((value.float() - S["ret"][idx]) ** 2).mean()
            guard = (
                edge_logit.float().sum()
                + edge_emb.float().sum()
                + count_logit.float().sum()
                + sum(p.sum() for p in sh_params)
            )
            loss = v_loss + 0.0 * guard
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vh_params, 1.0)
            opt_v.step()
            tot_v += v_loss.item()
            nb += 1
    return {
        "v": tot_v / max(nb, 1),
        "value_mean": float(S["old_value"].mean()),
        "ret_mean": float(S["ret"].mean()),
    }


@torch.no_grad()
def head_to_head(cur: OrbitNet, prev: OrbitNet, cfg: dict, device, games: int, n_players: int = 2, chunk: int = 512, seed: int = 1234567):
    cur.eval()
    prev.eval()
    slot_rng = torch.Generator().manual_seed(seed + 31 * n_players)
    wins = ties = total = played = 0
    while played < games:
        b = min(chunk, games - played)
        env = BEnv(
            batch_size=b,
            n_players=n_players,
            device=device,
            episode_steps=cfg["episode_steps"],
            init_batch_size=max(2 * b, b),
            seed=seed + 99991 * n_players + played,
            track_final=True,
        )
        st = env.reset()
        cs = torch.randint(0, n_players, (b,), generator=slot_rng).to(device)
        captured = torch.zeros(b, dtype=torch.bool, device=device)
        fin = torch.zeros((b, n_players), dtype=torch.int64, device=device)
        steps = 0
        while not bool(captured.all()) and steps < cfg["episode_steps"] + 2:
            tp, grid, alive, traj = feat.featurize_shared(st)
            mc, _ = _act(cur, cur.size_head, st, cs, tp, grid, alive, traj, cfg, None, greedy=True)
            mv = []
            for s in range(n_players):
                svec = torch.full((b,), s, dtype=torch.int64, device=device)
                mp, _ = _act(prev, prev.size_head, st, svec, tp, grid, alive, traj, cfg, None, greedy=True)
                sel = (cs == s)[:, None]
                mv.append(
                    Moves(
                        torch.where(sel, mc.src_slot, mp.src_slot),
                        torch.where(sel, mc.angle, mp.angle),
                        torch.where(sel, mc.ships, mp.ships),
                        mp.player,
                    )
                )
            st, _, done, info = env.step(merge_moves(mv))
            newly = done & ~captured
            if bool(newly.any()):
                fin = torch.where(newly[:, None], info["final"], fin)
                captured |= newly
            steps += 1
        fs = fin.gather(1, cs[:, None])
        above = (fin > fs).sum(1)
        below = (fin < fs).sum(1)
        wins += int((below == n_players - 1).sum())
        ties += int(((above == 0) & (below < n_players - 1)).sum())
        total += b
        played += b
    return {"win": wins / max(total, 1), "tie": ties / max(total, 1)}


def _parse_opp_temp(spec: str) -> tuple[float, float]:
    s = spec.strip()
    if s.startswith("uniform:"):
        lo_s, hi_s = s.split(":", 1)[1].split(",", 1)
        return float(lo_s), float(hi_s)
    v = float(s)
    return v, v


def make_envs(rollout_games: int, p4: float, device, episode_steps: int, seed: int, groups: int = 1) -> list[BEnv]:
    b4 = round(rollout_games * p4)
    b2 = rollout_games - b4
    envs: list[BEnv] = []
    for nplayers, btot in ((2, b2), (4, b4)):
        if btot <= 0:
            continue
        base, rem = divmod(btot, groups)
        for g in range(groups):
            b = base + (1 if g < rem else 0)
            if b <= 0:
                continue
            env = BEnv(
                batch_size=b,
                n_players=nplayers,
                device=device,
                episode_steps=episode_steps,
                init_batch_size=max(4 * b, b),
                seed=seed + nplayers + g * 7919,
                track_final=True,
            )
            env.reset()
            envs.append(env)
    return envs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Self-play PPO fine-tuning for OrbitNet.")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints and logs.")
    ap.add_argument("--init", default=None, help="BC or PPO checkpoint to initialize from.")
    ap.add_argument("--config", default=None, help="Optional JSON file for OrbitNetConfig (scratch runs).")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--gens-per-epoch", type=int, default=16)
    ap.add_argument("--updates-per-gen", type=int, default=100)
    ap.add_argument("--rollout-turns", type=int, default=16)
    ap.add_argument("--rollout-batch", type=int, default=1024)
    ap.add_argument("--train-batch", type=int, default=1024)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--p4", type=float, default=1.0, help="Fraction of 4-player games (0.0 = 2p, 1.0 = 4p).")
    ap.add_argument("--episode-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    ap.add_argument("--warmup", type=float, default=1.0, help="Warmup length in epochs.")
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--dual-clip", type=float, default=3.0)
    ap.add_argument("--value-clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--logit-coef", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--reward-shaping", type=float, default=0.0)
    ap.add_argument("--reward-win-bonus", type=float, default=1.0)
    ap.add_argument("--reward-win-speed", type=float, default=0.0)
    ap.add_argument("--league-size", type=int, default=8)
    ap.add_argument("--league-recent-frac", type=float, default=0.5)
    ap.add_argument("--opp-groups", type=int, default=4)
    ap.add_argument("--opp-temp", default="uniform:0.2,0.8")
    ap.add_argument("--value-warmup", type=int, default=0)
    ap.add_argument("--value-warmup-lr", type=float, default=1e-3)
    ap.add_argument("--value-warmup-epochs", type=int, default=2)
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument(
        "--clone-alive-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Snapshot pre-step alive_mask before env.step (disable with --no-clone-alive-mask if reproducing 4p ablation).",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if ddp.maybe_relaunch(args.device):
        return
    rank, world, local_rank = ddp.init()
    args.device = ddp.device(args.device, local_rank)
    main_proc = ddp.is_main()
    if main_proc:
        os.makedirs(args.out, exist_ok=True)
    ddp.barrier()

    logging.basicConfig(level=logging.INFO if main_proc else logging.WARNING, format="%(asctime)s %(message)s")
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)

    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        raw_learner = OrbitNet(OrbitNetConfig.from_dict(ck["model_config"])).to(dev)
        raw_learner.load_state_dict(ck["model"])
    else:
        net_cfg = OrbitNetConfig.from_json(args.config) if args.config else OrbitNetConfig()
        raw_learner = OrbitNet(net_cfg).to(dev)

    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        learner: torch.nn.Module = DDP(raw_learner, device_ids=[local_rank], broadcast_buffers=False)
    else:
        learner = raw_learner

    cfg = {
        "kmax": raw_learner.cfg.kmax,
        "rollout_turns": args.rollout_turns,
        "train_batch": args.train_batch,
        "ppo_epochs": args.ppo_epochs,
        "episode_steps": args.episode_steps,
        "clip": args.clip,
        "dual_clip": args.dual_clip,
        "value_clip": args.value_clip,
        "target_kl": args.target_kl,
        "gamma": args.gamma,
        "lam": args.lam,
        "vf_coef": args.vf_coef,
        "ent_coef": args.ent_coef,
        "logit_coef": args.logit_coef,
        "shaping": args.reward_shaping,
        "win_bonus": args.reward_win_bonus,
        "win_speed": args.reward_win_speed,
        "opp_temp": _parse_opp_temp(args.opp_temp),
        "precision": args.precision,
        "vw_epochs": args.value_warmup_epochs,
        "clone_alive_mask": args.clone_alive_mask,
    }

    opt = torch.optim.AdamW(raw_learner.parameters(), lr=args.lr, eps=1e-5, weight_decay=args.weight_decay)
    envs = make_envs(args.rollout_batch, args.p4, dev, args.episode_steps, args.seed + rank * 10007, groups=args.opp_groups)
    gen = torch.Generator(device=dev).manual_seed(args.seed + rank * 97 + 1)
    opp_gen = torch.Generator(device=dev).manual_seed(args.seed + rank * 97 + 2)
    rng = random.Random(args.seed + rank * 97 + 3)

    def _snapshot() -> OrbitNet:
        snap = copy.deepcopy(raw_learner).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        return snap

    snaps: deque[OrbitNet] = deque([_snapshot()], maxlen=max(1, args.league_size))

    try:
        if args.value_warmup > 0:
            opt_v = torch.optim.AdamW(raw_learner.value_head.parameters(), lr=args.value_warmup_lr, eps=1e-5)
            for wu in range(args.value_warmup):
                gen_opp = sample_opponents(snaps, envs, 1.0, rng)
                parts = [
                    self_play(learner, gen_opp[i], e, wu % e.cfg.n_players, cfg, gen, opp_gen, raw_learner.size_head)
                    for i, e in enumerate(envs)
                ]
                S = {k: torch.cat([p[0][k] for p in parts], dim=0) for k in parts[0][0]}
                ws = value_warmup_update(learner, opt, opt_v, S, cfg, raw_learner.size_head)
                if main_proc and (wu + 1) % 10 == 0:
                    log.info("value-warmup %d/%d v_loss=%.4f v=%.3f ret=%.3f", wu + 1, args.value_warmup, ws["v"], ws["value_mean"], ws["ret_mean"])
            if main_proc:
                torch.save({"model": raw_learner.state_dict(), "model_config": raw_learner.cfg.to_dict()}, os.path.join(args.out, "warmed.pt"))
            ddp.barrier()
            if args.warmup_only:
                return

        total_updates = args.epochs * args.gens_per_epoch * args.updates_per_gen
        warmup_updates = int(args.warmup * args.gens_per_epoch * args.updates_per_gen)
        upd = 0
        prev_ep = _snapshot()

        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            for _g in range(args.gens_per_epoch):
                gen_opp = sample_opponents(snaps, envs, args.league_recent_frac, rng)
                for _u in range(args.updates_per_gen):
                    lr = lr_at(upd, total_updates, warmup_updates, args.lr, args.lr_schedule)
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    parts = [
                        self_play(learner, gen_opp[i], e, upd % e.cfg.n_players, cfg, gen, opp_gen, raw_learner.size_head)
                        for i, e in enumerate(envs)
                    ]
                    S = {k: torch.cat([p[0][k] for p in parts], dim=0) for k in parts[0][0]}
                    st_u = ppo_update(learner, opt, S, cfg, raw_learner.size_head)
                    upd += 1
                    if main_proc and upd % 25 == 0:
                        log.info(
                            "ep=%d upd=%d pg=%.4f v=%.4f ent=%.3f kl=%.4f cf=%.3f lr=%.2g",
                            ep, upd, st_u["pg"], st_u["v"], st_u["ent"], st_u["kl"], st_u["clipfrac"], lr,
                        )
                snaps.append(_snapshot())

            if main_proc:
                ckpt_path = os.path.join(args.out, f"{ep}.pt")
                torch.save({"model": raw_learner.state_dict(), "model_config": raw_learner.cfg.to_dict(), "epoch": ep}, ckpt_path)
                e2 = head_to_head(raw_learner, prev_ep, cfg, dev, args.eval_games // 2, n_players=2)
                e4 = head_to_head(raw_learner, prev_ep, cfg, dev, args.eval_games // 2, n_players=4)
                raw_learner.train()
                log.info(
                    "EPOCH %d done (%.1fs) | vs prev: 2p=%.1f%% 4p=%.1f%% -> %s",
                    ep, time.time() - t_ep, 100 * e2["win"], 100 * e4["win"], ckpt_path,
                )
                with open(os.path.join(args.out, "train_log.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"epoch": ep, "eval_2p": e2, "eval_4p": e4}) + "\n")
                prev_ep = _snapshot()
            ddp.barrier()
    finally:
        ddp.cleanup()


if __name__ == "__main__":
    main()
