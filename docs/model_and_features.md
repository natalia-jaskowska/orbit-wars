# OrbitNet Architecture & Relative Game-State Representation

Orbit Wars runs on Kaggle's offline CPU Simulations runtime with roughly a **1-second per-turn budget** (plus a 60-second shared overage bank). `OrbitNet` (`orbit_wars.model.orbitnet`) was designed to maximize relational and temporal expressivity while remaining compact (**~13.4M parameters**) and fast enough for eager CPU inference across both 2-player and 4-player games.

## 1. Five Relative Feature Groups (`orbit_wars.model.features`)

All features are invariant to absolute board coordinates and player slot numbering (players are canonically ordered `[me, strongest_opp, 2nd_opp, 3rd_opp]` by total ships):

| Feature Group | Tensor Shape | Channels / Contents |
| :--- | :--- | :--- |
| **Global features** | `(B, 26)` | Live opponents, turn progress, ship rank, total fleet/garrison/production, non-comet production & count, comet presence, turns to next comet spawn, and 4×4 slot-ordered shares (garrison, fleets, production, planets) |
| **Planet features** | `(B, N, 8)` | Slot-ordered owner one-hot (4), signed log garrison, normalized production, log comet TTL, explicit `is_comet` flag |
| **Future planet features** | `(B, N, 32, 10)` | Over 32 future time buckets `[0, 1, …, 96+]`: log time, cumulative incoming fleet ships by player (4), signed net target balance, and per-player reachable garrison (4) |
| **Source-target features** | `(B, N, N, 32, 3)` | Over the same 32 time buckets: log time, normalized source-to-future-target distance, and sun clearance |
| **Fleet-size features** | `(B, N, N, 64, 5)` | Over 64 candidate fleet sizes `round((k+1)/64 * garrison)`: log ship count, arrival-time encoding (`1 - T/50`, `-1` unreachable), log defenders at arrival, garrison commitment fraction, and signed post-combat margin |

Working slot count is sliced to `N = 48` (sufficient for all ≤40 regular planets plus 4 active comets), cutting all `O(N²)` edge operations by ~44% with zero loss of information.

## 2. Co-Evolving Node + Edge Graph Transformer (`OrbitNet`)

- **Node stream (`d_model = 384`):** Global context linear embedding token prepended to `N` planet tokens (`Linear(entity) + PyramidEncoder(future_planet_grid)`).
- **Edge stream (`d_edge = 96`):** Each directed `(source, target)` edge is seeded once by concatenating:
  - `PyramidEncoder(fleet_size_grid)` → `d_edge // 2 = 48`
  - `PyramidEncoder(edge_time_grid)` → `d_edge // 4 = 24`
  - `Linear(src_node)` + `Linear(tgt_node)` → `12 + 12 = 24`
- **8 Residual `CoEvolvingBlock` layers (`O(N²)`):**
  - *Edge-augmented node self-attention:* edge states supply both per-head attention biases and value messages aggregated over incident edges (capturing garrison budget and multi-planet force concentration without `O(N³)` axial attention).
  - *Local edge update:* residual MLP updating each edge from its endpoint nodes and current edge state.
- **Four Output Heads:**
  1. **Launch count head:** categorical over `{0, …, 40}` launches per turn.
  2. **Source-target logits:** per-edge score `(B, N, N)` masked to legal reachable launches.
  3. **Fleet-size head (`SizeHead`):** 2-layer Transformer (`d_size = 64`, 4 heads) attending across the 64 candidate size buckets of each selected edge, enabling cross-bucket reasoning such as picking the smallest fleet that clears arrival defenders.
  4. **Value head:** scalar state value estimate from the global context token for PPO training.

## 3. Multi-Launch Decoding & Deployment Calibration (`orbit_wars.model.policy`)

Actions factorize as:
$$\log \pi(c, e_{1:c}, s_{1:c} \mid x) = \log P(c \mid x) + \sum_{i=1}^{c} \log P_{\text{PL}}(e_i \mid e_{<i}, x) + \sum_{i=1}^{c} \log P(s_i \mid e_i, x)$$

Selected `(source, target, size)` launches are converted into legal engine angles via batched leading-intercept aiming (`sim.geometry.first_connect`) and sequentially filtered against each planet's remaining garrison budget.

At deployment, greedy decoding applies two scalar calibration biases tuned via head-to-head arena matches:
- **`count_bias`** added to non-zero count logits (`count_head.bias[1:]`) to counter idle-turn under-sending under greedy argmax.
- **`size_bias`** applied as a linear `[0, 1]` ramp over each edge's valid candidate fleet sizes to correct systematic over- or under-commitment.
