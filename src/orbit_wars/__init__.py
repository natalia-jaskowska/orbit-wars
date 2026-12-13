"""Orbit Wars 19th Place Gold Medal solution package.

Provides:
- :mod:`orbit_wars.sim` — bit-exact batched GPU simulator, kinematics, and reach grids
- :mod:`orbit_wars.model` — OrbitNet graph transformer, relative featurization, and multi-launch policy
- :mod:`orbit_wars.training` — Bradley-Terry replay filtering, behavior cloning, self-play PPO, and calibration
- :mod:`orbit_wars.agents` — single-game CPU deployment agent, GPU-batched agent, and lightweight baselines
- :mod:`orbit_wars.eval` — GPU-batched head-to-head arena and TrueSkill-like ratings
- :mod:`orbit_wars.deploy` — Kaggle dual-format (2p/4p) runtime entrypoint
"""

__version__ = "1.0.0"
