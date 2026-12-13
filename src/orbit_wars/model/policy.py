"""Factored multi-launch OrbitNet policy: Plackett-Luce edge selection, fleet-size head,
leading-intercept decoding, deployment calibration biases, and dual-clipped PPO surrogate.
"""

from __future__ import annotations

import torch

from orbit_wars.sim import geometry as geo
from orbit_wars.sim.reach import FLIGHT_CAP
from orbit_wars.sim.step import Moves

from .features import bucket_sizes

_AIM_HORIZON = FLIGHT_CAP + 2
_NEG = -1e9


def legal_edges(size_grid: torch.Tensor, state, players: torch.Tensor) -> torch.Tensor:
    """Boolean ``[B, N, N]`` mask of legal directed launches (owned source, >=1 ship, reachable)."""
    B, P = size_grid.shape[:2]
    dev = size_grid.device
    reachable = (size_grid[..., 1] > -0.5).any(-1)
    pa = state.p_alive[:, :P]
    owned = pa & (state.p_owner[:, :P] == players[:, None])
    enough = state.p_ships[:, :P] >= 1
    legal = owned[:, :, None] & reachable & enough[:, :, None] & pa[:, None, :]
    eye = torch.eye(P, dtype=torch.bool, device=dev)[None]
    return legal & ~eye


def _size_candidates_multi(state, size_grid: torch.Tensor, chosen: torch.Tensor):
    """Gather candidate sizes, SizeHead features, and reachability masks for ``chosen [B, M]``."""
    B, P, _, K, F = size_grid.shape
    M = chosen.shape[1]
    has = chosen >= 0
    idx0 = chosen.clamp(min=0)
    feats = (
        size_grid.reshape(B, P * P, K, F)[:, None]
        .expand(B, M, P * P, K, F)
        .gather(2, idx0[:, :, None, None, None].expand(B, M, 1, K, F))
        .squeeze(2)
    )
    mask = feats[..., 1] > -0.5
    s = idx0 // P
    g = state.p_ships[:, :P].gather(1, s.reshape(B, M)).reshape(B, M)
    cand = bucket_sizes(g.reshape(-1), K).long().reshape(B, M, K)
    dummy0 = torch.arange(K, device=mask.device) == 0
    mask = (mask & has[..., None]) | ((~has)[..., None] & dummy0)
    return cand, feats, mask


def _edge_flat(edge_logit: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    B, P, _ = edge_logit.shape
    return torch.where(
        legal.reshape(B, P * P),
        edge_logit.reshape(B, P * P),
        edge_logit.new_full((), _NEG),
    )


def _pl_logp(eflat: torch.Tensor, picks: torch.Tensor, n_pick: torch.Tensor):
    """Plackett-Luce ordered log-probability of without-replacement edge picks + first-draw entropy."""
    B, _ = eflat.shape
    kmax = picks.shape[1]
    L = eflat.clone()
    ar = torch.arange(B, device=eflat.device)
    lp0 = torch.log_softmax(L, 1)
    ent0 = -(lp0.exp() * lp0).sum(1)
    logp = eflat.new_zeros(B)
    for i in range(kmax):
        lp = torch.log_softmax(L, 1)
        take = (picks[:, i] >= 0) & (i < n_pick)
        pj = picks[:, i].clamp(min=0)
        logp = logp + torch.where(
            take, lp.gather(1, pj[:, None]).squeeze(1), torch.zeros_like(logp)
        )
        if take.any():
            L = L.clone()
            L[ar[take], pj[take]] = _NEG
    return logp, ent0


def _size_logp_multi(
    size_head,
    edge_emb: torch.Tensor,
    chosen: torch.Tensor,
    cand_feats: torch.Tensor,
    size_idx: torch.Tensor,
    size_mask: torch.Tensor,
):
    B, P, _, dh = edge_emb.shape
    M = chosen.shape[1]
    pj = chosen.clamp(min=0)
    e_ch = edge_emb.reshape(B, P * P, dh).gather(1, pj[:, :, None].expand(B, M, dh))
    slogit = size_head(e_ch.reshape(B * M, dh), cand_feats.reshape(B * M, *cand_feats.shape[2:]))
    slogit = slogit.reshape(B, M, -1)
    slogit = torch.where(size_mask, slogit, slogit.new_full((), _NEG))
    slogp = torch.log_softmax(slogit, -1)
    sent = -(slogp.exp() * slogp).sum(-1)
    sel = slogp.gather(2, size_idx[:, :, None].clamp(min=0)).squeeze(2)
    return sel, sent


@torch.no_grad()
def sample_action(
    edge_logit: torch.Tensor,
    edge_emb: torch.Tensor,
    size_head,
    count_logit: torch.Tensor,
    legal: torch.Tensor,
    state,
    size_grid: torch.Tensor,
    *,
    kmax: int,
    generator: torch.Generator | None = None,
    greedy: bool = False,
    temperature: float | torch.Tensor = 1.0,
    count_bias: float = 0.0,
    size_bias: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Sample or greedily decode a multi-launch action ``(count, edges, fleet sizes)``.

    Optional deployment calibration biases:
    - ``count_bias``: added to non-zero launch count logits ``count_logit[:, 1:]``
    - ``size_bias``: linear 0..1 ramp added over valid candidate fleet sizes (>0 larger, <0 smaller)
    """
    B, P, _ = edge_logit.shape
    dev = edge_logit.device
    ar = torch.arange(B, device=dev)

    if count_bias:
        count_logit = count_logit.clone()
        count_logit[:, 1:] = count_logit[:, 1:] + float(count_bias)

    temper = (not greedy) and (
        bool((temperature != 1.0).any()) if torch.is_tensor(temperature) else temperature != 1.0
    )
    if temper:
        tb = (
            temperature.to(dev).clamp(min=0.02)
            if torch.is_tensor(temperature)
            else torch.full((B,), float(temperature), device=dev)
        )
        t_be = tb[:, None]
        t_sz = tb.repeat_interleave(kmax)[:, None]

    clogp = torch.log_softmax(count_logit / t_be if temper else count_logit, 1)
    count = (
        clogp.argmax(1)
        if greedy
        else torch.multinomial(clogp.exp(), 1, generator=generator).squeeze(1)
    )
    count_logp = clogp.gather(1, count[:, None]).squeeze(1)

    eflat = _edge_flat(edge_logit, legal)
    L = eflat.clone()
    picks = torch.full((B, kmax), -1, dtype=torch.long, device=dev)
    for i in range(kmax):
        avail = (L > _NEG / 2).any(1)
        take = (i < count) & avail
        probs = torch.log_softmax(L / t_be if temper else L, 1).exp()
        idx = (
            L.argmax(1)
            if greedy
            else torch.multinomial(probs, 1, generator=generator).squeeze(1)
        )
        picks[:, i] = torch.where(take, idx, torch.full_like(idx, -1))
        if take.any():
            L[ar[take], idx[take]] = _NEG
    valid = picks >= 0
    n_pick = valid.sum(1)
    edge_logp, _ = _pl_logp(eflat, picks, n_pick)

    cand, feats, smask = _size_candidates_multi(state, size_grid, picks)
    dh = edge_emb.shape[-1]
    e_ch = edge_emb.reshape(B, P * P, dh).gather(
        1, picks.clamp(min=0)[:, :, None].expand(B, kmax, dh)
    )
    slogit = size_head(e_ch.reshape(B * kmax, dh), feats.reshape(B * kmax, *feats.shape[2:]))
    slogit = torch.where(smask.reshape(B * kmax, -1), slogit, slogit.new_full((), _NEG))
    if size_bias:
        cf = cand.reshape(B * kmax, -1).float()
        vm = smask.reshape(B * kmax, -1)
        big = torch.where(vm, cf, cf.new_full((), -1e9)).amax(1, keepdim=True)
        sml = torch.where(vm, cf, cf.new_full((), 1e9)).amin(1, keepdim=True)
        ramp = ((cf - sml) / (big - sml).clamp(min=1e-6)).clamp(0, 1)
        slogit = torch.where(vm, slogit + float(size_bias) * ramp, slogit)
    if temper:
        slogit = slogit / t_sz
    slogp = torch.log_softmax(slogit, 1).reshape(B, kmax, -1)
    sidx = (
        slogp.argmax(2)
        if greedy
        else torch.multinomial(slogp.reshape(B * kmax, -1).exp(), 1, generator=generator)
        .squeeze(1)
        .reshape(B, kmax)
    )
    size_logp = (slogp.gather(2, sidx[:, :, None]).squeeze(2) * valid).sum(1)
    size = cand.gather(2, sidx[:, :, None]).squeeze(2)
    size = torch.where(valid, size, torch.zeros_like(size))
    sidx = torch.where(valid, sidx, torch.zeros_like(sidx))

    logp = count_logp + edge_logp + size_logp
    return {
        "chosen": picks,
        "size": size,
        "size_idx": sidx,
        "cand_feats": feats,
        "size_mask": smask,
        "count": count,
        "logp": logp,
    }


@torch.no_grad()
def decode_moves(state, players: torch.Tensor, chosen: torch.Tensor, size: torch.Tensor, slot_ref: torch.Tensor, traj: dict) -> Moves:
    """Convert chosen directed edges and fleet sizes into legal leading-intercept :class:`Moves`."""
    B = state.p_alive.shape[0]
    P = slot_ref.shape[1]
    dev = state.device
    K = chosen.shape[1]
    garrison = state.p_ships
    has = chosen >= 0
    idx0 = chosen.clamp(min=0)
    s = idx0 // P
    t = idx0 % P
    sz = size.clamp(min=1).long()
    candidate = has & (size >= 1)

    angle = torch.zeros((B, K), dtype=torch.float64, device=dev)
    connect = torch.zeros((B, K), dtype=torch.bool, device=dev)
    m = candidate.nonzero(as_tuple=False)
    if m.numel():
        mb, mk = m[:, 0], m[:, 1]
        sm, tm, szm = s[mb, mk], t[mb, mk], sz[mb, mk]
        sx, sy = state.p_x[mb, sm], state.p_y[mb, sm]
        off = state.p_radius[mb, sm] + 0.1
        bx = traj["bx"][mb, tm, :_AIM_HORIZON]
        by = traj["by"][mb, tm, :_AIM_HORIZON]
        kstar = geo.first_connect(
            sx, sy, off, geo.fleet_speed(szm), state.p_radius[mb, tm], bx, by
        )
        conn = kstar >= 0
        kk = kstar.clamp(min=0)
        akx = bx.gather(1, kk[:, None]).squeeze(1)
        aky = by.gather(1, kk[:, None]).squeeze(1)
        angle[mb, mk] = torch.atan2(aky - sy, akx - sx)
        connect[mb, mk] = conn

    remaining = garrison.clone()
    fire = torch.zeros((B, K), dtype=torch.bool, device=dev)
    for j in range(K):
        sj, szj = s[:, j], sz[:, j]
        commit = connect[:, j] & (remaining.gather(1, sj[:, None]).squeeze(1) >= szj)
        fire[:, j] = commit
        remaining.scatter_add_(
            1, sj[:, None], torch.where(commit, -szj, torch.zeros_like(szj))[:, None]
        )

    src = torch.where(fire, s, torch.full_like(s, -1))
    ang = torch.where(fire, angle, torch.zeros_like(angle))
    shp = torch.where(fire, sz, torch.zeros_like(sz))
    plr = players[:, None].expand(B, K).contiguous()
    return Moves(src, ang, shp, plr)


def action_logp(
    edge_logit: torch.Tensor,
    edge_emb: torch.Tensor,
    size_head,
    count_logit: torch.Tensor,
    legal: torch.Tensor,
    chosen: torch.Tensor,
    size_idx: torch.Tensor,
    cand_feats: torch.Tensor,
    size_mask: torch.Tensor,
    count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact factored action log-prob and count-invariant entropy."""
    clogp = torch.log_softmax(count_logit, 1)
    count_logp = clogp.gather(1, count[:, None]).squeeze(1)
    cent = -(clogp.exp() * clogp).sum(1)

    eflat = _edge_flat(edge_logit, legal)
    valid = chosen >= 0
    n_pick = valid.sum(1)
    edge_logp, eent0 = _pl_logp(eflat, chosen, n_pick)

    ssel, sent = _size_logp_multi(size_head, edge_emb, chosen, cand_feats, size_idx, size_mask)
    size_logp = (ssel * valid).sum(1)
    size_ent = (sent * valid).sum(1) / n_pick.clamp(min=1)

    new_logp = count_logp + edge_logp + size_logp
    entropy = cent + eent0 + size_ent
    return new_logp, entropy


def ppo_terms(
    edge_logit: torch.Tensor,
    edge_emb: torch.Tensor,
    size_head,
    count_logit: torch.Tensor,
    legal: torch.Tensor,
    chosen: torch.Tensor,
    size_idx: torch.Tensor,
    cand_feats: torch.Tensor,
    size_mask: torch.Tensor,
    count: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    *,
    clip: float,
    dual_clip: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual-clipped PPO policy loss, mean entropy, Schulman-k3 approx KL, and clip fraction."""
    new_logp, entropy = action_logp(
        edge_logit,
        edge_emb,
        size_head,
        count_logit,
        legal,
        chosen,
        size_idx,
        cand_feats,
        size_mask,
        count,
    )
    lr = new_logp - old_logp
    r = lr.exp()
    std = torch.min(r * adv, torch.clamp(r, 1 - clip, 1 + clip) * adv)
    surr = torch.where(adv < 0, torch.maximum(std, dual_clip * adv), std)
    approx_kl = ((r - 1) - lr).mean()
    clipfrac = ((r - 1).abs() > clip).float().mean()
    return (-surr).mean(), entropy.mean(), approx_kl, clipfrac
