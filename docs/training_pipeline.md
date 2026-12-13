# Training & Calibration Pipeline (`orbit_wars.training`)

Separate end-to-end pipelines are trained for **2-player** and **4-player** games because 4-player FFA dynamics (multi-front threats, opportunism, and CPU runtime contention across 4 co-located processes) differ substantially from 1v1 play.

## Stage 1: Drift-Correct Replay Selection (`replay_ladder.py`)

Kaggle's daily Orbit Wars episode dumps contain `TeamNames`, `rewards`, and turn-by-turn `steps`, without live submission IDs or historical leaderboard snapshots. Using a single static score cutoff mis-rates earlier games as the overall ladder strengthens.

Instead, `replay_ladder.py` reconstructs a **Bradley-Terry MLE rating per `(day, format)`** over a trailing 3-day rolling window from pairwise win/loss outcomes, then applies a recency-tilted top-N ramp (`keep_topn`) keeping the top `N_today` teams on the latest day and tapering linearly to the top 1 team over the preceding `N_span` days.

## Stage 2: Fleet-Tracking Target Reconstruction (`extract_replays.py`)

Naive angle-matching misidentifies ~11% of launches when planets orbit or align. `extract_replays.py` recovers exact ground-truth targets by:
1. Pairing each turn's `action[t]` with the **pre-action** observation `obs[t - 1]` (since `obs[t]` already reflects the deducted garrison and spawned fleet).
2. Tracking every player-owned fleet by `fleet_id` from appearance to disappearance and matching its final position to the landing planet.

## Stage 3: Behavior Cloning (`bc.py`)

Behavior cloning trains all policy heads (count, Plackett-Luce edges, and per-edge fleet sizes) directly with the exact same factored log-probability used by PPO (`policy.action_logp`).

- **Fork-safe dataset storage:** samples are packed into contiguous raw pickle byte blobs indexed by NumPy offset tables so multi-worker `DataLoader` processes share memory cleanly under Linux fork without copy-on-write bloat.
- **Multi-GPU DDP:** shards are partitioned disjointly across GPUs with synchronized min-steps-per-epoch locking and cosine LR scheduling.
- **Fast iteration:** pure BC provides a strong standalone agent and fast architecture signal before committing GPU hours to RL.

## Stage 4: Self-Play PPO Fine-Tuning (`ppo.py`)

Starting from a BC checkpoint (or from scratch), `ppo.py` runs fully-batched GPU self-play on `BEnv`:

1. **Policy-frozen value-head warm-up (`--value-warmup` / `--warmup-only`):** BC leaves the value head randomly initialized; warming up only `value_head` via bootstrapped GAE regression avoids initial advantage noise and KL-storms.
2. **Snapshot league self-play:** opponents are drawn independently per slot and sub-environment group from a rolling queue of past checkpoints at per-game sampled temperatures (`--opp-temp uniform:0.2,0.8`) to prevent policy cycling.
3. **Stability controls:** dual-clipped PPO surrogate (`dual_clip=3.0`), PPO2 clipped value loss, Schulman-k3 KL early stopping (synchronized across DDP ranks via max all-reduce), count-invariant mean size entropy, and alpha-style legal-edge logit L2 regularization.
4. **Head-to-head checkpoint selection:** every epoch is evaluated greedily against the previous epoch in both 2p and 4p matches rather than relying solely on training loss.

## Stage 5: Head-to-Head Calibration & Dual-Format Deployment (`calibration.py`, `deploy/submission_main.py`)

Because idle turns dominate imitation NLL, greedy decoding systematically under-sends fleets unless calibrated. Both `count_bias` (baked into `count_head.bias[1:]`) and `size_bias` (applied at inference via `deploy.json`) are searched via paired-seed head-to-head GPU matches.

Final submitted `OrbitNet` deployment configuration (`configs/deploy.json`):

| Format | Training Pipeline | `count_bias` (baked) | `size_bias` (runtime) |
| :--- | :--- | ---: | ---: |
| **2-Player** | Behavior Cloning (`OrbitNet`) + Calibration | `+1.73` | `-1.01` |
| **4-Player** | Behavior Cloning → Value Warm-up → Self-Play PPO + Calibration | `+0.68` | `-1.33` |
