"""Batched, parity-tested GPU simulator for Kaggle Orbit Wars."""

from .config import (
    BOARD_SIZE,
    CENTER,
    COMET_PRODUCTION,
    COMET_RADIUS,
    COMET_SPAWN_STEPS,
    DEFAULT_COMET_SPEED,
    DEFAULT_EPISODE_STEPS,
    DEFAULT_SHIP_SPEED,
    EMPTY_OWNER,
    F_MAX_INIT,
    HOME_SHIPS,
    NEUTRAL_OWNER,
    P_MAX,
    PLANET_CLEARANCE,
    ROTATION_RADIUS_LIMIT,
    SPEED_EXP,
    SPEED_LOG_DENOM_SHIPS,
    SUN_RADIUS,
    GameConfig,
)
from .env import BatchedOrbitWars, BEnv, moves_from_engine
from .generate import reset_batch
from .generate_fast import reset_batch_fast
from .state import BatchState
from .step import Moves, step

__all__ = [
    "BOARD_SIZE",
    "CENTER",
    "COMET_PRODUCTION",
    "COMET_RADIUS",
    "COMET_SPAWN_STEPS",
    "DEFAULT_COMET_SPEED",
    "DEFAULT_EPISODE_STEPS",
    "DEFAULT_SHIP_SPEED",
    "EMPTY_OWNER",
    "F_MAX_INIT",
    "HOME_SHIPS",
    "NEUTRAL_OWNER",
    "P_MAX",
    "PLANET_CLEARANCE",
    "ROTATION_RADIUS_LIMIT",
    "SPEED_EXP",
    "SPEED_LOG_DENOM_SHIPS",
    "SUN_RADIUS",
    "GameConfig",
    "BatchState",
    "Moves",
    "step",
    "reset_batch",
    "reset_batch_fast",
    "BEnv",
    "BatchedOrbitWars",
    "moves_from_engine",
]
