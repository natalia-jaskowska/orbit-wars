"""Single source of truth for OrbitNet feature dimensions and bucket schedules."""

from __future__ import annotations

import math

# --- Fleet-size candidate grid (per directed source->target pair) ---
# 64 candidate fleet sizes: round((k + 1) / 64 * source_garrison)
# Channels: [log1p(size), arrival encoding, log1p(defenders at arrival), commitment fraction, signed margin]
N_SIZE_BUCKETS = 64
N_SIZE_FEATS = 5

# --- Future time buckets (32 start turns; final bucket spans [96, inf)) ---
TIME_BUCKETS = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18,
    20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 70, 78, 86, 92, 96,
)
N_TIME_BUCKETS = len(TIME_BUCKETS)
N_NODE_TIME_FEATS = 10  # time + incoming[4] + net balance + reachable garrison[4]
N_EDGE_TIME_FEATS = 3   # time + distance(src->tgt at t) + sun clearance
TIME_LOG_NORM = math.log1p(96.0)

# --- Entity & global context ---
N_ENTITY_FEATS = 8      # owner one-hot(4) + signed-log garrison + production + log-ttl + is_comet
N_CONTEXT_FEATS = 26    # 10 global scalars + 4x4 slot-ordered per-player shares

# --- Working padded entity slots (<= 40 planets + 4 active comets) ---
N_RL = 48

# --- Normalization & game constants ---
NON_COMET_TTL = 1000.0
COMET_SPAWN_STEPS = (50, 150, 250, 350, 450)
SIZE_LOG_NORM = math.log1p(1024.0)
GARRISON_LOG_NORM = 3.5
