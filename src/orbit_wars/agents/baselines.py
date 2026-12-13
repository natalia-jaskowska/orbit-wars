"""Lightweight GPU-native baseline agents (``nearest`` and ``lead``) for smoke tests and sanity checks."""

from __future__ import annotations

import torch

from orbit_wars.sim import geometry as geo
from orbit_wars.sim.state import BatchState
from orbit_wars.sim.step import Moves

from .gpu_agent import BatchedAgent


class NearestBaseline(BatchedAgent):
    """Send ``target_ships + 1`` directly toward the nearest non-owned planet."""

    def bact(self, state: BatchState, players) -> Moves:
        pl = geo.as_player_tensor(players, state.B, state.device)
        tgt_slot, owned, has_target = geo.nearest_target(state, pl)
        tgt_ships = torch.gather(state.p_ships, 1, tgt_slot)
        need = tgt_ships + 1
        fire = owned & has_target[:, None] & (state.p_ships >= need)
        tx = torch.gather(state.p_x, 1, tgt_slot)
        ty = torch.gather(state.p_y, 1, tgt_slot)
        angle = torch.atan2(ty - state.p_y, tx - state.p_x)
        return geo.pack_moves(state, pl, fire, angle, need)


class LeadBaseline(BatchedAgent):
    """Nearest-target baseline using exact leading-intercept aiming."""

    def __init__(self, buffer: int = 0):
        self.buffer = int(buffer)

    def bact(self, state: BatchState, players) -> Moves:
        dev = state.device
        B, P = state.p_alive.shape
        pl = geo.as_player_tensor(players, B, dev)
        tgt_slot, owned, has_target = geo.nearest_target(state, pl)
        tgt_ships = torch.gather(state.p_ships, 1, tgt_slot)
        need = tgt_ships + 1 + self.buffer
        valid = owned & has_target[:, None] & (state.p_ships >= need)

        fire = torch.zeros((B, P), dtype=torch.bool, device=dev)
        angle = torch.zeros((B, P), dtype=torch.float64, device=dev)
        ships = torch.zeros((B, P), dtype=torch.int64, device=dev)

        idx = valid.nonzero(as_tuple=False)
        if idx.numel():
            bsel, ssel = idx[:, 0], idx[:, 1]
            tsel = tgt_slot[bsel, ssel]
            sx = state.p_x[bsel, ssel]
            sy = state.p_y[bsel, ssel]
            off = state.p_radius[bsel, ssel] + 0.1
            tgt_r = state.p_radius[bsel, tsel]
            need_p = need[bsel, ssel]
            speed = geo.fleet_speed(need_p)

            rot_skip = (state.step[bsel] == 0).long()
            bx, by = geo.target_trajectory(
                state.p_x[bsel, tsel],
                state.p_y[bsel, tsel],
                tgt_r,
                state.angular_velocity[bsel],
                rot_skip,
            )
            k_star = geo.first_connect(sx, sy, off, speed, tgt_r, bx, by)
            connect = k_star >= 0
            kk = k_star.clamp(min=0)
            akx = bx.gather(1, kk[:, None]).squeeze(1)
            aky = by.gather(1, kk[:, None]).squeeze(1)
            ang_p = torch.atan2(aky - sy, akx - sx)

            fire[bsel, ssel] = connect
            angle[bsel, ssel] = ang_p
            ships[bsel, ssel] = need_p
        return geo.pack_moves(state, pl, fire, angle, ships)
