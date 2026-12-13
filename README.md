# Kaggle Orbit Wars — 19th Place Gold Medal Solution

[![Rank](https://img.shields.io/badge/Kaggle_LB-19th_(Gold)-FFD700?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/orbit-wars/leaderboard)
[![Writeup](https://img.shields.io/badge/Kaggle-Solution_Writeup-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)

Open-source, modular Python implementation of our **19th Place Gold Medal** solution in **[Kaggle Orbit Wars](https://www.kaggle.com/competitions/orbit-wars)** by **[Maciej Sypetkowski](https://github.com/maciej-sypetkowski)** and **[Natalia Jaśkowska](https://github.com/natalia-jaskowska)**.

> **300k–700k+ transitions/sec GPU simulator + compact 13.4M-param co-evolving graph transformer (`OrbitNet`).**
> Separate 2-player and 4-player pipelines combining per-day Bradley-Terry replay filtering, fleet-tracking behavior cloning, self-play PPO fine-tuning, and head-to-head deployment calibration — running comfortably under Kaggle's ~1s/turn CPU runtime budget.

---

## Competition Results & Kaggle Artifacts

| Metric / Artifact | Details |
| :--- | :--- |
| **Final Leaderboard** | **19th Place** — **Gold Medal** |
| **Competition** | [Kaggle Orbit Wars](https://www.kaggle.com/competitions/orbit-wars) |
| **Solution Writeup** | [19th Place Gold Writeup (Kaggle)](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup) |
| **Deployment Formats** | Separate calibrated `OrbitNet` checkpoints dispatched automatically for **2-player** and **4-player** games |

---

## Model Architecture (`OrbitNet`)

<p align="center">
  <img src="docs/architecture.png" alt="OrbitNet Architecture Diagram" width="100%" />
</p>

---

## Key Engineering Contributions

### 1. Fast Bit-Exact GPU Simulator (`orbit_wars.sim`)
The official single-game CPU Python interpreter runs at roughly **150–300 transitions / second** under comparable random fleet launches, starving RL rollouts and evaluation sweeps. Rewriting the full 7-phase engine (orbiting planets, elliptical comets, swept-disc collisions, combat, and termination) as batched `float64` tensor operations removes that bottleneck completely:

| Batch Size (`B`) | 2-Player (`tx/s`) | 4-Player (`tx/s`) | Step Time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: |
| 256 | ~61,000 | ~68,000 | ~4 ms | 0.1 GB |
| 1,024 | ~242,000 | ~264,000 | ~4 ms | 0.5 GB |
| 4,096 | ~571,000 | ~675,000 | ~6–7 ms | 1.9 GB |
| 8,192 | ~732,000 | ~911,000 | ~9–11 ms | 3.5 GB |

See [`docs/simulator.md`](docs/simulator.md) for parity invariants, dynamic swept-width optimization, and zero-I/O GPU board generation (`BEnv`).

### 2. Relative Game-State Representation & Compact `OrbitNet` (~13.4M)
Designed to stay small enough for eager CPU inference within Kaggle's 1s/turn budget while capturing both current board structure and future orbital/comet trajectories:

| Feature Group | Shape | Contents |
| :--- | :--- | :--- |
| **Global features** | `(B, 26)` | Live opponents, turn, ship rank, total fleet/garrison/production, non-comet stats, comet presence & next spawn countdown, and 4×4 slot-ordered per-player shares |
| **Planet features** | `(B, N, 8)` | Slot-ordered owner one-hot (4), signed log garrison, production, log comet TTL, `is_comet` flag |
| **Future planet features** | `(B, N, 32, 10)` | Over 32 future time buckets `[0..96+]`: log time, incoming fleet ships by player (4), signed target balance, and per-player reachable garrison (4) |
| **Source-target features** | `(B, N, N, 32, 3)` | Over the same 32 future time buckets: log time, relative source-to-future-target distance, and sun clearance |
| **Fleet-size features** | `(B, N, N, 64, 5)` | Over 64 candidate fleet sizes per directed pair: candidate ship count, arrival-time encoding, estimated defenders at arrival, commitment fraction, and signed post-combat margin |

- **Co-evolving trunk (`d_model=384, d_edge=96, 8 layers`):** edge-augmented node self-attention (`O(N²)`) alternates with local endpoint-to-edge updates.
- **Factored multi-launch heads:** predicts launch count (`0..40`), directed edge logits (Plackett-Luce without replacement), a 2-layer transformer `SizeHead` over the 64 candidate sizes per chosen edge, and a value estimate for PPO.
- **Leading-intercept decode:** chosen `(source, target, size)` triples are aimed at future intercept positions and filtered against per-planet garrison budgets.

See [`docs/model_and_features.md`](docs/model_and_features.md) for architectural details.

### 3. Behavior Cloning, Self-Play PPO & Deployment Calibration
2-player and 4-player agents are trained and calibrated as **separate pipelines** from start to finish:

| Stage | Module | Role in Solution |
| :--- | :--- | :--- |
| **Replay Rating** | `orbit_wars.training.replay_ladder` | Reconstructs drift-correct per-day Bradley-Terry team ratings per format over a rolling window (no stale leaderboard cutoffs) |
| **Target Extraction** | `orbit_wars.training.extract_replays` | Pairs `action[t]` with pre-action `obs[t-1]` and tracks every launched fleet from spawn to landing to recover exact target planets |
| **Behavior Cloning** | `orbit_wars.training.bc` | Multi-GPU DDP imitation learning directly optimizing the factored multi-launch log-prob; provides a strong standalone agent and fast architecture iteration |
| **RL / PPO Fine-Tuning** | `orbit_wars.training.ppo` | Policy-frozen value-head warm-up, snapshot-league self-play (`--league-size`, `--opp-temp`), dual-clipped PPO, KL early stopping, and greedy head-to-head checkpoint evaluation |
| **Deployment Calibration** | `orbit_wars.training.calibration` | Head-to-head search over `count_bias` (launch tempo) and `size_bias` (per-launch fleet commitment) applied before greedy argmax |

Final submitted deployment calibration (`configs/deploy.json`):

| Format | Training Pipeline | `count_bias` (baked) | `size_bias` (runtime) |
| :--- | :--- | ---: | ---: |
| **2-Player** | Behavior Cloning (`OrbitNet`) + Calibration | `+1.73` | `-1.01` |
| **4-Player** | Behavior Cloning → Value Warm-up → Self-Play PPO + Calibration | `+0.68` | `-1.33` |

See [`docs/training_pipeline.md`](docs/training_pipeline.md) for the complete training and calibration breakdown.

---

## Repository Structure

```text
.
├── configs/
│   ├── orbitnet.json                # OrbitNet architecture hyperparameters (~13.4M params)
│   ├── train_bc.json                # Reference Behavior Cloning hyperparameters
│   ├── train_ppo.json               # Reference PPO self-play fine-tuning hyperparameters
│   └── deploy.json                  # Dual-format 2p/4p deployment & calibration config
├── docs/
│   ├── architecture.png             # OrbitNet architecture diagram (from official writeup)
│   ├── simulator.md                 # Fast GPU simulator architecture, parity & throughput benchmarks
│   ├── model_and_features.md        # OrbitNet, 5 relative feature groups & multi-launch decoding
│   └── training_pipeline.md         # Bradley-Terry replay filtering, BC, PPO & calibration
├── scripts/
│   ├── benchmark_sim.py             # Standalone GPU/CPU simulator throughput benchmark
│   └── package_submission.py        # Builds dual-format Kaggle submission.tar.gz bundle
├── src/orbit_wars/
│   ├── cli.py                       # Unified CLI (`orbit-wars`)
│   ├── ddp.py                       # Transparent multi-GPU DDP launcher & collectives
│   ├── sim/
│   │   ├── config.py                # Engine constants & GameConfig
│   │   ├── state.py                 # Batched float64/int64 game state tensors
│   │   ├── step.py                  # Bit-exact 7-phase turn dynamics (planets, comets, combat)
│   │   ├── generate.py              # Bit-exact reference reset wrapper
│   │   ├── generate_fast.py         # GPU-vectorized board & comet-schedule generator
│   │   ├── env.py                   # Rolling auto-reset GPU environment (`BEnv`)
│   │   ├── geometry.py              # Batched leading-intercept aiming & fleet speeds
│   │   ├── kinematics.py            # Numba CPU swept-collision & reach helpers
│   │   ├── reach.py                 # Bit-exact Numba CPU + CUDA reachability grids
│   │   └── bench.py                 # Simulator throughput benchmark
│   ├── model/
│   │   ├── constants.py             # Feature dimensions & bucket schedules
│   │   ├── features.py              # On-device 5-group relative featurization
│   │   ├── orbitnet.py              # OrbitNet (PyramidEncoder, CoEvolvingBlock, SizeHead)
│   │   └── policy.py                # Plackett-Luce multi-launch sampling, biases & PPO terms
│   ├── training/
│   │   ├── replay_ladder.py         # Per-day Bradley-Terry replay ranking
│   │   ├── extract_replays.py       # Fleet-tracking target extraction into BC shards
│   │   ├── bc.py                    # Multi-GPU Behavior Cloning trainer
│   │   ├── ppo.py                   # Multi-GPU self-play PPO trainer with value warm-up
│   │   └── calibration.py           # count_bias baking & head-to-head bias grid sweep
│   ├── agents/
│   │   ├── cpu_agent.py             # Single-game CPU deployment agent
│   │   ├── gpu_agent.py             # GPU-batched OrbitNet agent for arena evaluation
│   │   └── baselines.py             # Lightweight native GPU baselines (`nearest`, `lead`)
│   ├── eval/
│   │   └── arena.py                 # Rolling GPU head-to-head arena & timing profiler
│   └── deploy/
│       └── submission_main.py       # Kaggle Simulations `main.py` with 2p/4p auto-dispatch
└── tests/                           # Unit & parity test suite
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/natalia-jaskowska/orbit-wars.git
cd orbit-wars
pip install -e ".[dev]"
# Optional: install kaggle-environments for reference engine parity tests
pip install -e ".[eval]"
```

### 2. Run the Test Suite
```bash
pytest -v
```

### 3. Benchmark the Batched GPU Simulator
```bash
orbit-wars sim-bench --steps 80
```

### 4. End-to-End Training & Calibration Pipeline
```bash
# 1) Filter Kaggle episode dumps via per-day Bradley-Terry ratings & extract BC shards
orbit-wars extract \
  --episodes-dir data/orbit_episodes \
  --manifest data/manifest.csv \
  --n-today 16 --n-span 21 --window 3 --won-only \
  --out data/bc_shards

# 2) Train OrbitNet with multi-GPU Behavior Cloning (run separately for --n-players 2 and 4)
orbit-wars train-bc \
  --data data/bc_shards \
  --out outputs/bc_2p \
  --n-players 2 --epochs 16 --lr 5e-4 --lr-schedule cosine

# 3) Optional: warm up the value head and fine-tune with self-play PPO (used in 4p)
orbit-wars train-ppo \
  --init outputs/bc_4p/model.pt \
  --out outputs/ppo_4p \
  --p4 1.0 --value-warmup 60 --league-size 8 --opp-groups 4 --lr 5e-6

# 4) Sweep (count_bias, size_bias) head-to-head and bake count_bias into the checkpoint
orbit-wars calibrate sweep \
  --candidate outputs/bc_2p/model.pt \
  --baseline outputs/bc_2p/model_ep10.pt \
  --count-biases 1.2 1.5 1.73 2.0 --size-biases -1.5 -1.01 -0.5 0.0 \
  --players 2 --games 512

# 5) Evaluate models or baselines in the GPU arena
orbit-wars eval outputs/bc_2p/model.pt:count_bias=1.73,size_bias=-1.01 lead -n 256

# 6) Package the dual-format Kaggle submission bundle (submission.tar.gz)
python scripts/package_submission.py \
  --ckpt-2p outputs/bc_2p/model.pt --count-bias-2p 1.73 --size-bias-2p -1.01 \
  --ckpt-4p outputs/ppo_4p/4.pt --count-bias-4p 0.68 --size-bias-4p -1.33 \
  --out submission.tar.gz
```

---

## Authors

- **[Maciej Sypetkowski](https://github.com/maciej-sypetkowski)** ([Kaggle](https://www.kaggle.com/maciejsypetkowski))
- **[Natalia Jaśkowska](https://github.com/natalia-jaskowska)** ([Kaggle](https://www.kaggle.com/nataliajakowska))

All code in this repository is released under the **MIT License**.

## Citation

```bibtex
@misc{orbit_wars_2026_19th_place,
  title  = {Kaggle Orbit Wars: 19th Place Gold Medal Solution (Fast GPU Simulator, OrbitNet, Behavior Cloning, Self-Play PPO, and Calibration)},
  author = {Sypetkowski, Maciej and Ja{\'s}kowska, Natalia},
  year   = {2026},
  url    = {https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup}
}
```
