"""Single source of truth for Orbit Wars constants and per-game configuration.

Every value mirrors the canonical ``kaggle_environments`` Orbit Wars interpreter
so the simulator can run without importing ``kaggle_environments`` at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Board geometry ---
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1

# --- Board generation ---
PLANET_CLEARANCE = 7
MIN_PLANET_GROUPS = 5
MAX_PLANET_GROUPS = 10
MIN_STATIC_GROUPS = 3
COMET_SPAWN_STEPS = (50, 150, 250, 350, 450)

# --- Defaults ---
DEFAULT_EPISODE_STEPS = 500
DEFAULT_SHIP_SPEED = 6.0
DEFAULT_COMET_SPEED = 4.0
HOME_SHIPS = 10

# Fleet speed curve: speed = 1 + (maxSpeed - 1) * (ln(ships) / ln(1000)) ** 1.5
SPEED_LOG_DENOM_SHIPS = 1000.0
SPEED_EXP = 1.5

# Fixed planet-slot capacity: 20-40 planets + 4 comet slots (comet groups never overlap).
P_MAX = 64

# Initial fleet allocation (grows dynamically on demand so no fleet is ever dropped).
F_MAX_INIT = 256

EMPTY_OWNER = -2
NEUTRAL_OWNER = -1


@dataclass(frozen=True)
class GameConfig:
    """Per-episode configuration mirroring the Orbit Wars engine configuration."""

    n_players: int
    episode_steps: int = DEFAULT_EPISODE_STEPS
    ship_speed: float = DEFAULT_SHIP_SPEED
    comet_speed: float = DEFAULT_COMET_SPEED
    f_max_init: int = F_MAX_INIT

    def __post_init__(self) -> None:
        if self.n_players not in (2, 4):
            raise ValueError(f"n_players must be 2 or 4, got {self.n_players}")
