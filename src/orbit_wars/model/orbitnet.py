"""OrbitNet: compact (~13.4M param) co-evolving node+edge graph transformer for Orbit Wars.

Architecture:
- **Node stream:** global context token + per-planet token (entity embedding +
  :class:`PyramidEncoder` over 32 future time buckets of target threat curves).
- **Edge stream:** per directed ``(source, target)`` edge seeded from a
  :class:`PyramidEncoder` over 64 candidate fleet sizes, a :class:`PyramidEncoder`
  over 32 future geometry buckets, and source/target node projections.
- **Trunk:** 8 residual :class:`CoEvolvingBlock` layers performing edge-augmented
  node self-attention (O(N^2)) followed by local endpoint-to-edge updates.
- **Heads:** launch count (``0..kmax``), directed edge logits, transformer-based
  :class:`SizeHead` over the 64 candidate fleet sizes of each chosen edge, and a
  scalar value head for PPO fine-tuning.

Parameter names are kept identical to the competition checkpoints so trained
``.pt`` state dicts load with ``strict=True``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import (
    N_CONTEXT_FEATS,
    N_EDGE_TIME_FEATS,
    N_ENTITY_FEATS,
    N_NODE_TIME_FEATS,
    N_SIZE_BUCKETS,
    N_SIZE_FEATS,
)


@dataclass
class OrbitNetConfig:
    """Architecture hyperparameters for :class:`OrbitNet` (~13.4M params at default widths)."""

    n_entity_feats: int = N_ENTITY_FEATS
    n_context_feats: int = N_CONTEXT_FEATS
    n_node_time_feats: int = N_NODE_TIME_FEATS
    n_edge_time_feats: int = N_EDGE_TIME_FEATS
    n_size_feats: int = N_SIZE_FEATS
    d_model: int = 384
    d_edge: int = 96
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 1152
    d_size: int = 64
    n_size_layers: int = 2
    n_size_heads: int = 4
    d_size_ff: int = 256
    dropout: float = 0.0
    kmax: int = 40
    size_enc_chans: tuple[int, ...] = (16, 32, 64)
    edge_time_enc_chans: tuple[int, ...] = (16, 32)
    node_time_enc_chans: tuple[int, ...] = (16, 32)

    @classmethod
    def from_dict(cls, data: dict) -> OrbitNetConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        for key in ("size_enc_chans", "edge_time_enc_chans", "node_time_enc_chans"):
            if key in valid and isinstance(valid[key], list):
                valid[key] = tuple(valid[key])
        return cls(**valid)

    @classmethod
    def from_json(cls, path: str | Path) -> OrbitNetConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)


class PyramidEncoder(nn.Module):
    """Strided 1D CNN over a bucket axis (64 size buckets or 32 time buckets) -> summary vector."""

    def __init__(self, n_feats: int, d_out: int, chans: tuple[int, ...] = (16, 32, 64)):
        super().__init__()
        dims = [n_feats, *chans, d_out]
        layers: list[nn.Module] = [nn.Conv1d(dims[0], dims[1], 3, padding=1), nn.GELU()]
        for cin, cout in zip(dims[1:-1], dims[2:], strict=True):
            layers += [nn.Conv1d(cin, cout, 4, 2, 1), nn.GELU()]
        self.net = nn.Sequential(*layers)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        *lead, D, F_in = grid.shape
        x = grid.reshape(-1, D, F_in).transpose(1, 2)
        return self.net(x).mean(-1).reshape(*lead, -1)


class CoEvolvingBlock(nn.Module):
    """One residual co-evolution layer: edge-augmented node attention + local edge MLP update."""

    def __init__(self, cfg: OrbitNetConfig):
        super().__init__()
        d, de, h = cfg.d_model, cfg.d_edge, cfg.n_heads
        self.h = h
        self.dh = d // h
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.edge_bias = nn.Linear(de, h)
        self.edge_msg = nn.Linear(de, d)
        self.o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, d))
        self.norm_e = nn.LayerNorm(de)
        self.edge_up = nn.Sequential(nn.Linear(2 * d + de, de), nn.GELU(), nn.Linear(de, de))

    def forward(
        self, h: torch.Tensor, E: torch.Tensor, node_kpm: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m, d = h.shape
        n = m - 1
        H, dh = self.h, self.dh

        x = self.norm1(h)
        q, k, v = self.qkv(x).split(d, dim=-1)
        q = q.view(b, m, H, dh).transpose(1, 2)
        k = k.view(b, m, H, dh).transpose(1, 2)
        v = v.view(b, m, H, dh).transpose(1, 2)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        eb = self.edge_bias(E).permute(0, 3, 1, 2)
        score = score + F.pad(eb, (1, 0, 1, 0))
        if node_kpm is not None:
            score = score.masked_fill(node_kpm[:, None, None, :], float("-inf"))
        attn = torch.softmax(score, dim=-1)
        node_agg = attn @ v

        em = self.edge_msg(E).view(b, n, n, H, dh)
        edge_agg = torch.einsum("bhst,bsthd->bhsd", attn[:, :, 1:, 1:], em)
        node_agg = node_agg + F.pad(edge_agg, (0, 0, 1, 0))
        out = node_agg.transpose(1, 2).reshape(b, m, d)
        h = h + self.o(out)
        h = h + self.ff(self.norm2(h))

        node = h[:, 1:]
        hs = node.unsqueeze(2).expand(b, n, n, d)
        ht = node.unsqueeze(1).expand(b, n, n, d)
        E = E + self.edge_up(torch.cat([hs, ht, self.norm_e(E)], dim=-1))
        return h, E


class SizeHead(nn.Module):
    """2-layer Transformer over the 64 candidate fleet-size buckets of a chosen directed edge."""

    def __init__(
        self,
        d_in: int,
        d: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        n_feats: int = N_SIZE_FEATS,
        k: int = N_SIZE_BUCKETS,
    ):
        super().__init__()
        self.feat_proj = nn.Linear(n_feats, d)
        self.emb_proj = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(k, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out = nn.Linear(d, 1)
        nn.init.orthogonal_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, emb: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        tok = self.feat_proj(feats) + self.pos + self.emb_proj(emb).unsqueeze(-2)
        kpm = feats[..., 1] <= -0.5
        kpm = kpm & ~kpm.all(-1, keepdim=True)
        enc = self.encoder(tok, src_key_padding_mask=kpm)
        return self.out(enc).squeeze(-1)


class OrbitNet(nn.Module):
    """Co-evolving node+edge graph transformer with multi-launch count, edge, size, and value heads."""

    def __init__(self, config: OrbitNetConfig | None = None):
        super().__init__()
        config = config or OrbitNetConfig()
        self.cfg = config
        d, de = config.d_model, config.d_edge

        self.context_embed = nn.Linear(config.n_context_feats, d)
        self.entity_embed = nn.Linear(config.n_entity_feats, d)
        self.node_time_encoder = PyramidEncoder(
            config.n_node_time_feats, d, config.node_time_enc_chans
        )

        self.d_size_out = de // 2
        self.d_etime_out = de // 4
        rem = de - self.d_size_out - self.d_etime_out
        self.d_src_out = rem // 2
        self.d_tgt_out = rem - self.d_src_out

        self.size_encoder = PyramidEncoder(
            config.n_size_feats, self.d_size_out, config.size_enc_chans
        )
        self.edge_time_encoder = PyramidEncoder(
            config.n_edge_time_feats, self.d_etime_out, config.edge_time_enc_chans
        )
        self.src_node_enc = nn.Linear(d, self.d_src_out)
        self.tgt_node_enc = nn.Linear(d, self.d_tgt_out)

        self.blocks = nn.ModuleList([CoEvolvingBlock(config) for _ in range(config.n_layers)])
        self.edge_logit = nn.Linear(de, 1)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.count_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, config.kmax + 1))
        self.size_head = SizeHead(
            de,
            config.d_size,
            config.n_size_layers,
            config.n_size_heads,
            config.d_size_ff,
            n_feats=config.n_size_feats,
        )

        nn.init.orthogonal_(self.edge_logit.weight, gain=0.01)
        nn.init.zeros_(self.edge_logit.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)
        nn.init.orthogonal_(self.count_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.count_head[-1].bias)
        with torch.no_grad():
            self.count_head[-1].bias[1] = 0.5

    def forward(
        self,
        context: torch.Tensor,
        entity: torch.Tensor,
        node_time_grid: torch.Tensor,
        edge_time_grid: torch.Tensor,
        size_grid: torch.Tensor,
        alive_mask: torch.Tensor | None = None,
        chosen: torch.Tensor | None = None,
        cand_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(value, edge_logit, edge_emb, size_logit, count_logit)``."""
        b, n, _ = entity.shape
        ctx = self.context_embed(context).unsqueeze(1)
        ent = self.entity_embed(entity) + self.node_time_encoder(node_time_grid)
        h = torch.cat([ctx, ent], dim=1)
        nr = ent + ctx
        E = torch.cat(
            [
                self.size_encoder(size_grid),
                self.edge_time_encoder(edge_time_grid),
                self.src_node_enc(nr)[:, :, None, :].expand(b, n, n, self.d_src_out),
                self.tgt_node_enc(nr)[:, None, :, :].expand(b, n, n, self.d_tgt_out),
            ],
            dim=-1,
        )

        node_kpm: torch.Tensor | None = None
        if alive_mask is not None:
            keep_ctx = torch.ones((b, 1), dtype=torch.bool, device=entity.device)
            node_kpm = torch.cat([keep_ctx, alive_mask], dim=1).logical_not()

        for blk in self.blocks:
            h, E = blk(h, E, node_kpm)

        ctx_emb = h[:, 0]
        edge_logit = self.edge_logit(E).squeeze(-1)
        value = self.value_head(ctx_emb).squeeze(-1)
        count_logit = self.count_head(ctx_emb)
        if chosen is not None and cand_feats is not None:
            de = E.shape[-1]
            idx = chosen[:, 0].clamp(min=0)
            e_ch = E.reshape(b, n * n, de).gather(
                1, idx[:, None, None].expand(b, 1, de)
            ).squeeze(1)
            size_logit = self.size_head(e_ch, cand_feats)
        else:
            size_logit = edge_logit.new_zeros((b, 1))
        return value, edge_logit, E, size_logit, count_logit

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
