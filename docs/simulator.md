# Fast Batched GPU Simulator (`orbit_wars.sim`)

The official single-game `kaggle_environments` Orbit Wars Python interpreter runs at roughly **150–300 transitions / second** under comparable random fleet launches, which is orders of magnitude too slow for large-scale self-play PPO, head-to-head tournament evaluation, and deployment calibration sweeps.

`orbit_wars.sim` re-implements the full 7-phase Orbit Wars turn loop as dense `float64` PyTorch tensor operations, reaching **300,000–700,000+ transitions / second per GPU** while preserving frame-by-frame numerical parity with the reference engine.

## Engine Phase Order & Parity Invariants

Each call to `orbit_wars.sim.step(state, moves)` executes the exact canonical phase order:

1. **Comet expiration & spawning** — activate scheduled 4-way symmetric comet groups at steps `{50, 150, 250, 350, 450}`.
2. **Fleet launches** — validate `[src_slot, angle, ships]` sequentially in player-ascending order so multiple launches from the same planet observe the running garrison.
3. **Production** — every owned alive planet (including captured comets) adds its production.
4. **End-of-tick planet trajectories** — orbiting planets (`orbital_r + radius < 50`) rotate via absolute angle `initial_angle + ω * step`; comets advance along precomputed elliptical paths.
5. **Fleet movement & swept collision** — fleet speed follows `1 + (maxSpeed - 1) * (ln(ships) / ln(1000))^1.5` (capped at `6.0`). Continuous swept point-vs-moving-disc checks resolve hits against all collidable bodies, breaking ties by **lowest planet ID** (preserved via id-ascending planet slots). Out-of-bounds and sun-crossing checks run after planet collisions.
6. **Commit movement & cleanup** — update planet positions, remove expired comets before combat, and mark resolved fleets dead.
7. **Combat & termination** — aggregate arriving fleets per owner, resolve multi-player combat (`top1 - top2`, zero survivors on top tie) against the garrison, and score finished games (`step >= episode_steps - 2` or `<= 1` player alive).

### Key Implementation Details

- **Full `float64` geometry:** swept collisions are sharp boundary predicates; `float32` flips edge-case hits.
- **Dynamic swept-width:** the `[B, W, P]` collision tensor spans only the live fleet footprint `W` instead of the full fleet allocation, cutting compute and memory by ~10× at large batch sizes.
- **Growable fleet buffers:** because the reference engine allows an unbounded fleet list, fleet tensors dynamically double in capacity on demand rather than silently dropping launches.
- **Zero-I/O rolling reset (`BEnv`):** `generate_fast.py` mints distributionally faithful starting boards and elliptical comet schedules directly on GPU (`~4k–20k boards/s`), amortizing episode resets to sub-millisecond tensor copies.

## Throughput Benchmark (Single GPU)

Measured with `orbit-wars sim-bench` (comparable random fleet launches across planets):

| Batch Size (`B`) | 2-Player (`tx/s`) | 4-Player (`tx/s`) | Step Time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: |
| 256 | ~61,000 | ~68,000 | ~4 ms | 0.1 GB |
| 1,024 | ~242,000 | ~264,000 | ~4 ms | 0.5 GB |
| 4,096 | ~571,000 | ~675,000 | ~6–7 ms | 1.9 GB |
| 8,192 | ~732,000 | ~911,000 | ~9–11 ms | 3.5 GB |
