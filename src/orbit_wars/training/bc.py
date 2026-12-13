"""Multi-GPU Behavior Cloning trainer for :class:`OrbitNet` on extracted replay shards."""

from __future__ import annotations

import argparse
import dataclasses as dc
import glob
import json
import math
import os
import pickle
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from orbit_wars import ddp
from orbit_wars.agents.cpu_agent import build_state_from_obs
from orbit_wars.model import features as feat
from orbit_wars.model import policy
from orbit_wars.model.orbitnet import OrbitNet, OrbitNetConfig
from orbit_wars.sim.config import EMPTY_OWNER
from orbit_wars.sim.state import BatchState


def stack_states(states: list[BatchState]) -> BatchState:
    """Concatenate ``B=1`` :class:`BatchState` objects into a batched ``BatchState``."""
    Fmax = max(s.f_alive.shape[1] for s in states)
    Lmax = max(s.cg_paths.shape[3] for s in states)
    s0 = states[0]
    kw: dict = {}
    for f in dc.fields(s0):
        name = f.name
        if name in ("cfg", "device"):
            continue
        if name == "comet_schedule":
            kw[name] = [x for s in states for x in s.comet_schedule]
            continue
        if name == "cg_paths":
            ts = []
            for s in states:
                t = s.cg_paths
                L = t.shape[3]
                if L < Lmax:
                    t = torch.cat([t, t.new_zeros((1, 5, 4, Lmax - L, 2))], 3)
                ts.append(t)
            kw[name] = torch.cat(ts, 0)
            continue
        if name.startswith("f_"):
            fill = EMPTY_OWNER if name == "f_owner" else 0
            ts = []
            for s in states:
                t = getattr(s, name)
                Fc = t.shape[1]
                if Fc < Fmax:
                    t = torch.cat([t, torch.full((1, Fmax - Fc), fill, dtype=t.dtype)], 1)
                ts.append(t)
            kw[name] = torch.cat(ts, 0)
            continue
        kw[name] = torch.cat([getattr(s, name) for s in states], 0)
    return BatchState(cfg=s0.cfg, device=s0.device, **kw)


class ReplayBCDataset(Dataset):
    """Fork-safe packed-bytes replay dataset avoiding copy-on-write duplication across workers."""

    def __init__(self, blobs: list[bytes], locs: np.ndarray, weights: np.ndarray, max_launch: int):
        self.blobs = blobs
        self.locs = locs
        self.weights = weights
        self.max_launch = max_launch

    def __len__(self) -> int:
        return len(self.locs)

    def __getitem__(self, i: int):
        si, a, b = self.locs[i]
        s = pickle.loads(self.blobs[int(si)][int(a) : int(b)])
        st = build_state_from_obs(s["obs"], s["turn"], n_players=s["n_players"], device="cpu")
        id2slot = {int(p[0]): j for j, p in enumerate(s["obs"]["planets"])}
        fr = torch.full((self.max_launch,), -1, dtype=torch.int64)
        to = torch.full((self.max_launch,), -1, dtype=torch.int64)
        sp = torch.zeros((self.max_launch,), dtype=torch.int64)
        k = 0
        seen: set[tuple[int, int]] = set()
        for frm, tgt, sh in sorted(s.get("launches", []), key=lambda x: -int(x[2])):
            fs, ts = id2slot.get(int(frm)), id2slot.get(int(tgt))
            if fs is None or ts is None or fs == ts or (fs, ts) in seen or k >= self.max_launch:
                continue
            seen.add((fs, ts))
            fr[k], to[k], sp[k] = fs, ts, sh
            k += 1
        return st, fr, to, sp, int(s["player"]), float(self.weights[i])


def collate_bc(batch):
    states, fr, to, sp, players, w = zip(*batch, strict=True)
    return (
        stack_states(list(states)),
        torch.stack(fr),
        torch.stack(to),
        torch.stack(sp),
        torch.tensor(players, dtype=torch.int64),
        torch.tensor(w, dtype=torch.float32),
    )


def lr_at(step: int, total: int, warmup: int, base: float, min_frac: float = 0.0) -> float:
    """Linear warmup followed by cosine annealing."""
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
    return base * (min_frac + (1.0 - min_frac) * cos)


def _load_shard(path: str, n_players: int, min_pct: float, winners_only: bool):
    chunks: list[bytes] = []
    lens: list[int] = []
    scores: list[float] = []
    with open(path, "rb") as fh:
        samples = pickle.load(fh)
    for s in samples:
        if s["n_players"] != n_players:
            continue
        if min_pct > 0.0 and s.get("score", 0.0) < min_pct:
            continue
        if winners_only and not s.get("won", 0):
            continue
        blob = pickle.dumps(s, protocol=pickle.HIGHEST_PROTOCOL)
        chunks.append(blob)
        lens.append(len(blob))
        scores.append(float(s.get("score", 0.0) or 0.0))
    return b"".join(chunks), lens, scores


def _to_dev(st: BatchState, dev: torch.device) -> BatchState:
    for f in dc.fields(st):
        v = getattr(st, f.name)
        if torch.is_tensor(v):
            setattr(st, f.name, v.to(dev))
    st.device = dev
    return st


def _prepare_targets(st, fr, to, sp, grid, legal, kmax: int):
    B, P, M = fr.shape[0], grid.shape[1], fr.shape[1]
    cflat = fr.clamp(min=0) * P + to.clamp(min=0)
    elegal = (
        legal.reshape(B, 1, P * P)
        .expand(B, M, P * P)
        .gather(2, cflat[:, :, None])
        .squeeze(2)
        .bool()
    )
    keep = (fr >= 0) & (to >= 0) & (fr < P) & (to < P) & elegal
    chosen = torch.where(keep, cflat, torch.full_like(cflat, -1))
    npick = keep.sum(1)
    count = npick.clamp(max=kmax)
    cand, feats, smask = policy._size_candidates_multi(st, grid, chosen)
    sd = torch.where(
        smask, (cand - sp[:, :, None]).abs(), torch.full_like(cand, torch.iinfo(cand.dtype).max)
    )
    size_idx = sd.argmin(2)
    return chosen, npick, count, feats, smask, size_idx


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train OrbitNet with multi-GPU Behavior Cloning.")
    ap.add_argument("--data", required=True, help="Directory containing extracted shard_*.pkl files.")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints and logs.")
    ap.add_argument("--init", default=None, help="Optional checkpoint to fine-tune (default: train from scratch).")
    ap.add_argument("--config", default=None, help="Optional JSON file for OrbitNetConfig.")
    ap.add_argument("--n-players", type=int, choices=[2, 4], default=2)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-frac", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--min-pct", type=float, default=0.0)
    ap.add_argument("--winners-only", action="store_true")
    ap.add_argument("--score-weight", choices=("none", "linear"), default="none")
    ap.add_argument("--data-frac", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--d-ff", type=int, default=1152)
    ap.add_argument("--kmax", type=int, default=40)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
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

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)

    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        raw_model = OrbitNet(OrbitNetConfig.from_dict(ck["model_config"])).to(dev)
        raw_model.load_state_dict(ck["model"])
    else:
        cfg = (
            OrbitNetConfig.from_json(args.config)
            if args.config
            else OrbitNetConfig(d_model=args.d_model, d_ff=args.d_ff, kmax=args.kmax)
        )
        raw_model = OrbitNet(cfg).to(dev)

    if main_proc:
        print(
            f"OrbitNet ({raw_model.num_parameters() / 1e6:.2f}M params) | "
            f"n_players={args.n_players} | world={world}",
            flush=True,
        )
    raw_model.train()
    kmax = raw_model.cfg.kmax

    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False)
    else:
        model = raw_model
    if args.compile and dev.type == "cuda":
        if world > 1:
            import torch._dynamo as _dynamo

            _dynamo.config.optimize_ddp = False
        model = torch.compile(model)

    all_shards = sorted(glob.glob(os.path.join(args.data, "shard_*.pkl")))
    if not all_shards:
        raise SystemExit(f"No shard_*.pkl files found in {args.data}")
    n_val = max(1, round(args.val_frac * len(all_shards))) if args.val_frac > 0 else 0
    val_shards = all_shards[:n_val]
    train_pool = all_shards[n_val:]
    train_shards = train_pool[rank::world] if world > 1 else train_pool
    val_shards = val_shards[rank::world] if world > 1 else val_shards

    loader = partial(
        _load_shard,
        n_players=args.n_players,
        min_pct=args.min_pct,
        winners_only=args.winners_only,
    )

    def _load_set(shard_list: list[str], frac: float):
        bl, lc, sc = [], [], []
        if shard_list:
            with Pool(min(16, max(1, len(shard_list)))) as pool:
                for blob, lens, scs in pool.imap_unordered(loader, shard_list):
                    si = len(bl)
                    bl.append(blob)
                    p = 0
                    for L in lens:
                        lc.append((si, p, p + L))
                        p += L
                    sc.extend(scs)
        lc_arr = np.asarray(lc, dtype=np.int64).reshape(-1, 3)
        sc_arr = np.asarray(sc, dtype=np.float32)
        if frac < 1.0 and len(lc_arr):
            idx = np.random.RandomState(args.seed).permutation(len(lc_arr))[
                : int(len(lc_arr) * frac)
            ]
            lc_arr, sc_arr = lc_arr[idx], sc_arr[idx]
        return bl, lc_arr, sc_arr

    blobs, locs, scores = _load_set(train_shards, args.data_frac)
    val_blobs, val_locs, _ = _load_set(val_shards, 1.0)
    if args.score_weight == "linear":
        ms = float(scores.mean()) if len(scores) else 1.0
        weights = (np.where(scores > 0, scores, ms) / (ms or 1.0)).astype(np.float32)
    else:
        weights = np.ones(len(locs), dtype=np.float32)

    ds = ReplayBCDataset(blobs, locs, weights, max_launch=kmax)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_bc,
        drop_last=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers else None,
    )
    val_dl = None
    if len(val_locs):
        val_ds = ReplayBCDataset(val_blobs, val_locs, np.ones(len(val_locs), dtype=np.float32), kmax)
        val_dl = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_bc
        )

    opt = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, args.beta2),
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = len(dl)
    if world > 1:
        t = torch.tensor([-steps_per_epoch], device=dev)
        ddp.all_reduce_(t, "max")
        steps_per_epoch = -int(t.item())
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    epochs = math.ceil(total_steps / max(steps_per_epoch, 1)) if args.max_steps > 0 else args.epochs
    warmup_steps = int(args.warmup_frac * total_steps)
    use_amp = dev.type == "cuda"

    @torch.no_grad()
    def _val_nll(max_batches: int = 20) -> float:
        assert val_dl is not None
        model.eval()
        tot, cnt = 0.0, 0
        for i, (st, fr, to, sp, players, _) in enumerate(val_dl):
            if i >= max_batches:
                break
            st = _to_dev(st, dev)
            fr, to, sp, players = fr.to(dev), to.to(dev), sp.to(dev), players.to(dev)
            timepack, grid, alive, _ = feat.featurize_shared(st)
            ctx, ent, ntg, etg = feat.featurize_player(st, players, timepack)
            legal = policy.legal_edges(grid, st, players)
            chosen, npick, count, feats_s, smask, size_idx = _prepare_targets(
                st, fr, to, sp, grid, legal, kmax
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(ctx, ent, ntg, etg, grid, alive)
            logp, _ = policy.action_logp(
                out[1].float(),
                out[2].float(),
                raw_model.size_head,
                out[4].float(),
                legal,
                chosen,
                size_idx,
                feats_s,
                smask,
                count,
            )
            nll = (-logp).clamp(max=50.0 * npick.clamp(min=1).to(logp.dtype))
            tot += float(nll.sum())
            cnt += int(nll.numel())
        model.train()
        v = torch.tensor([tot, cnt], device=dev, dtype=torch.float64)
        if world > 1:
            ddp.all_reduce_(v, "sum")
        return float(v[0] / max(v[1].item(), 1.0))

    val_log = open(os.path.join(args.out, "val.jsonl"), "w", encoding="utf-8") if (main_proc and val_dl) else None
    gstep = 0
    t0 = time.time()
    try:
        for ep in range(epochs):
            agg = {"c": 0.0, "e": 0.0, "s": 0.0, "n": 0}
            for step_i, (st, fr, to, sp, players, w) in enumerate(dl):
                if step_i >= steps_per_epoch:
                    break
                if args.lr_schedule == "cosine":
                    lr = lr_at(gstep, total_steps, warmup_steps, args.lr, args.min_lr_frac)
                    for g in opt.param_groups:
                        g["lr"] = lr
                st = _to_dev(st, dev)
                fr, to, sp, players, w = fr.to(dev), to.to(dev), sp.to(dev), players.to(dev), w.to(dev)
                timepack, grid, alive, _ = feat.featurize_shared(st)
                ctx, ent, ntg, etg = feat.featurize_player(st, players, timepack)
                legal = policy.legal_edges(grid, st, players)
                chosen, npick, count, feats_s, smask, size_idx = _prepare_targets(
                    st, fr, to, sp, grid, legal, kmax
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    val, edge_logit, edge_emb, _, count_logit = model(ctx, ent, ntg, etg, grid, alive)
                logp, _ = policy.action_logp(
                    edge_logit.float(),
                    edge_emb.float(),
                    raw_model.size_head,
                    count_logit.float(),
                    legal,
                    chosen,
                    size_idx,
                    feats_s,
                    smask,
                    count,
                )
                nll = (-logp).clamp(max=50.0 * npick.clamp(min=1).to(logp.dtype))
                loss = (nll * w).sum() / w.sum().clamp(min=1e-6) + 0.0 * val.float().sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                gstep += 1

                with torch.no_grad():
                    c_nll = float(F.cross_entropy(count_logit.float(), count))
                agg["c"] += c_nll
                agg["e"] += float(loss)
                agg["s"] += float(npick.float().mean())
                agg["n"] += 1
                if main_proc and gstep % 50 == 0:
                    n = agg["n"]
                    sps = gstep * args.batch_size * world / max(time.time() - t0, 1e-6)
                    print(
                        f"{time.strftime('%H:%M:%S')} ep{ep} step{gstep} "
                        f"action_nll {agg['e']/n:.3f} count_nll {agg['c']/n:.3f} "
                        f"mean_launch {agg['s']/n:.2f} lr {opt.param_groups[0]['lr']:.2g} "
                        f"({sps:.0f} samp/s)",
                        flush=True,
                    )
                    agg = {"c": 0.0, "e": 0.0, "s": 0.0, "n": 0}
                if val_dl is not None and gstep % args.val_every == 0:
                    vnll = _val_nll()
                    if val_log is not None:
                        val_log.write(
                            json.dumps({"step": gstep, "val_nll": round(vnll, 4), "train_loss": round(float(loss), 4)})
                            + "\n"
                        )
                        val_log.flush()
                        print(f"  [val] step{gstep} val_nll {vnll:.3f}", flush=True)
                if 0 < total_steps <= gstep:
                    break

            if main_proc:
                ck = {
                    "model": raw_model.state_dict(),
                    "model_config": raw_model.cfg.to_dict(),
                    "epoch": ep,
                }
                torch.save(ck, os.path.join(args.out, "model.pt"))
                if args.save_every and (ep + 1) % args.save_every == 0:
                    torch.save(ck, os.path.join(args.out, f"model_ep{ep + 1:02d}.pt"))
            ddp.barrier()
            if 0 < total_steps <= gstep:
                break
    finally:
        if val_log is not None:
            val_log.close()
        ddp.cleanup()


if __name__ == "__main__":
    main()
