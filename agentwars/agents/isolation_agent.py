"""Winning Isolation Arena agent: Bayesian Belief Tracking + Iterative Deepening Simultaneous Search."""

from __future__ import annotations

from collections import OrderedDict
from itertools import islice
import math
import random
import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory
from agentwars.core.metrics import SearchMetrics
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_LISTS,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    Action,
    IsolationArenaState,
    IsolationObservation,
    bitboard_dilate,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import (
    _CELL_CENTRALITY,
    WIN_SCORE,
    evaluate_isolation_state,
    evaluate_raw_state,
    flood_fill_component,
    survival_capacity,
    voronoi_territory,
)
from agentwars.agents.isolation_bomb import (
    best_bomb_countdown,
    can_escape_own_bomb,
    counter_bomb_safe_moves,
    should_contest_bomb_pickup,
)

INNER_7X7_MASK = sum(1 << (r * 9 + c) for r in range(1, 8) for c in range(1, 8))

_EXACT = 0
_LOWER = 1
_UPPER = 2


def _d4_transform_coord(dr: int, dc: int, mode: int) -> tuple[int, int]:
    """Apply dihedral D4 symmetry mode (0..7) to relative coordinates in [-2, 2]."""
    if mode == 0:
        return dr, dc
    if mode == 1:
        return dr, -dc
    if mode == 2:
        return -dr, dc
    if mode == 3:
        return -dr, -dc
    if mode == 4:
        return dc, -dr
    if mode == 5:
        return -dc, dr
    if mode == 6:
        return dc, dr
    return -dc, -dr


def canonical_local_pattern(
    my_pos: int,
    obstacles: int,
    trails: int,
    placed_bomb_cell: int,
    opp_pos: Optional[int],
    action: Action,
) -> tuple[Hashable, Any]:
    """Build a D4-canonicalized 5x5 local geometry key + transformed action.

    Encodes walls/obstacles (1), trails (2), placed bomb (4), opponent (3), and open (0)
    in the 5x5 neighborhood around `my_pos`, folded across all 8 dihedral symmetries so
    any tactical corner/pocket/bomb blunder generalizes across the entire 9x9 board.
    """
    mr, mc = divmod(my_pos, 9)
    grid: list[int] = []
    for dr in range(-2, 3):
        r = mr + dr
        for dc in range(-2, 3):
            c = mc + dc
            if not (0 <= r < 9 and 0 <= c < 9):
                grid.append(1)  # board edge wall
                continue
            idx = r * 9 + c
            bit = 1 << idx
            if opp_pos is not None and idx == opp_pos:
                grid.append(3)
            elif idx == placed_bomb_cell:
                grid.append(4)
            elif obstacles & bit:
                grid.append(1)
            elif trails & bit:
                grid.append(2)
            else:
                grid.append(0)

    kind, val = action
    if kind == "move":
        tr, tc = divmod(val, 9)
        adr, adc = tr - mr, tc - mc
    else:
        adr, adc = 0, 0

    best_patch: Optional[tuple[int, ...]] = None
    best_act: Any = None
    for mode in range(8):
        t_cells = [0] * 25
        for i, v in enumerate(grid):
            if v == 0:
                continue
            dr, dc = divmod(i, 5)
            ndr, ndc = _d4_transform_coord(dr - 2, dc - 2, mode)
            t_cells[(ndr + 2) * 5 + (ndc + 2)] = v
        patch = tuple(t_cells)
        if kind == "move":
            t_act: Any = ("rel", _d4_transform_coord(adr, adc, mode))
        else:
            t_act = ("bomb", val)
        if best_patch is None or patch < best_patch or (patch == best_patch and t_act < best_act):
            best_patch = patch
            best_act = t_act

    return ("iso5x5", best_patch), best_act


class _SearchTimeout(Exception):
    """Internal exception raised when iterative deepening exhausts its deadline."""


class IsolationOpponentModel:
    """Online behavioral & instinct tracker (inspired by Hindsight & ECC)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_opp_pos: Optional[int] = None
        self.prev_my_pos: Optional[int] = None
        self.prev_turn: int = -1
        self.observations: int = 0
        self.approach_events: int = 0
        self.bomb_rushes: int = 0
        self.mirror_events: int = 0

    def observe(self, obs: IsolationObservation, prev_pickup_active: bool) -> None:
        if obs.opp_pos is not None:
            if (
                self.prev_opp_pos is not None
                and self.prev_turn == obs.turn - 1
                and obs.opp_pos != self.prev_opp_pos
            ):
                self.observations += 1
                if chebyshev_dist(obs.opp_pos, obs.my_pos) < chebyshev_dist(self.prev_opp_pos, obs.my_pos):
                    self.approach_events += 1
                if prev_pickup_active and chebyshev_dist(obs.opp_pos, CENTER_CELL) < chebyshev_dist(self.prev_opp_pos, CENTER_CELL):
                    self.bomb_rushes += 1
                if self.prev_my_pos is not None and obs.opp_pos == 80 - obs.my_pos:
                    self.mirror_events += 1
            self.prev_opp_pos = obs.opp_pos
            self.prev_turn = obs.turn
        else:
            self.prev_opp_pos = None
        self.prev_my_pos = obs.my_pos

    def profile(self) -> tuple[float, float]:
        """Return adaptive (worst_weight, vor_scale) tuned to observed opponent style."""
        if self.observations < 3:
            return 0.65, 12.0
        agg = self.approach_events / self.observations
        if agg >= 0.55:
            return 0.72, 13.5
        if agg <= 0.25:
            return 0.56, 12.0
        return 0.65, 12.0


class BeliefTracker:
    """Bayesian + Swarm-Weighted bitboard belief tracker under 5x5 fog of war."""

    def __init__(self) -> None:
        self.opp_model = IsolationOpponentModel()
        self._zeros: list[float] = [0.0] * 81
        self._next_probs: list[float] = [0.0] * 81
        self._v_buf: list[int] = [0] * 8
        self._w_buf: list[float] = [0.0] * 8
        self._fwd: list[int] = [0] * 6
        self._bwd: list[int] = [0] * 6
        self.reset()

    def reset(self) -> None:
        self.turn: int = 0
        self.remembered_trails: int = 0
        self.trail_probability: list[float] = [0.0] * 81
        self.opp_belief_mask: int = 0
        self.opp_probs: list[float] = [0.0] * 81
        self._next_probs[0:81] = self._zeros
        self.last_seen_opp_pos: Optional[int] = None
        self.last_seen_turn: int = 0
        self.hidden_turns: int = 0
        self.opp_has_bomb: bool = False
        self.prev_pickup_active: bool = False
        self.last_placed_bomb_cell: Optional[int] = None
        self.opp_model.reset()

    def _normalize_probs(self, mask: int) -> None:
        total = 0.0
        m = mask
        while m:
            lsb = m & -m
            total += self.opp_probs[lsb.bit_length() - 1]
            m ^= lsb
        if total > 0.0:
            inv = 1.0 / total
            m = mask
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                self.opp_probs[idx] *= inv
                m ^= lsb
        elif mask:
            u = 1.0 / mask.bit_count()
            m = mask
            while m:
                lsb = m & -m
                self.opp_probs[lsb.bit_length() - 1] = u
                m ^= lsb

    def sample_stratified_particles(
        self, k: int = 8, rng: Optional[random.Random] = None
    ) -> list[int]:
        """Zero-allocation systematic stratified resampling of `k` opponent particles."""
        if k <= 0 or self.opp_belief_mask == 0:
            return []
        if self.last_seen_opp_pos is not None and self.last_seen_turn == self.turn:
            return [self.last_seen_opp_pos]
        step = 1.0 / k
        u0 = (rng.random() if rng is not None else 0.5) * step
        out: list[int] = []
        cdf = 0.0
        target = u0
        m = self.opp_belief_mask
        last_idx = 0
        while m and len(out) < k:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            last_idx = idx
            m ^= lsb
            cdf += self.opp_probs[idx]
            while cdf >= target and len(out) < k:
                out.append(idx)
                target += step
        while len(out) < k:
            out.append(last_idx)
        return out

    def top_k_opponent_cells(self, k: int = 3) -> list[tuple[int, float]]:
        """Return up to `k` highest-probability (cell, weight) opponent hypotheses."""
        if self.last_seen_opp_pos is not None and self.last_seen_turn == self.turn:
            return [(self.last_seen_opp_pos, 1.0)]
        cands = [
            (idx, self.opp_probs[idx])
            for idx in range(81)
            if (self.opp_belief_mask & (1 << idx)) and self.opp_probs[idx] > 0.0
        ]
        if not cands:
            m = self.opp_belief_mask
            out: list[tuple[int, float]] = []
            while m and len(out) < k:
                lsb = m & -m
                out.append((lsb.bit_length() - 1, 1.0))
                m ^= lsb
            w = 1.0 / max(1, len(out))
            return [(c, w) for c, _ in out]
        cands.sort(key=lambda item: item[1], reverse=True)
        top = cands[:k]
        s = sum(w for _, w in top)
        return [(c, w / s) for c, w in top] if s > 0.0 else top

    def most_likely_opp_pos(self, fallback: int = CENTER_CELL) -> int:
        top = self.top_k_opponent_cells(1)
        return top[0][0] if top else fallback

    def update(self, obs: IsolationObservation) -> tuple[int, int]:
        """Update belief state from current observation; return (opp_belief_mask, known_trails)."""
        # 1. Detect bomb blast clearing trails
        if self.last_placed_bomb_cell is not None and obs.placed_bomb_cell is None:
            blast = BLAST_MASKS[self.last_placed_bomb_cell]
            self.remembered_trails &= ~blast
            m = blast
            while m:
                lsb = m & -m
                self.trail_probability[lsb.bit_length() - 1] = 0.0
                m ^= lsb
            self.last_placed_bomb_cell = None
        if obs.placed_bomb_cell is not None:
            self.last_placed_bomb_cell = obs.placed_bomb_cell

        if obs.bomb_pickup_pos == CENTER_CELL:
            self.remembered_trails &= ~(1 << CENTER_CELL)
            self.trail_probability[CENTER_CELL] = 0.0

        # 2. Merge currently visible 5x5 trails
        self.remembered_trails = (self.remembered_trails & ~obs.visible_mask) | obs.visible_trails
        cleared_vis = obs.visible_mask & ~obs.visible_trails
        m = cleared_vis
        while m:
            lsb = m & -m
            self.trail_probability[lsb.bit_length() - 1] = 0.0
            m ^= lsb
        m = obs.visible_trails
        while m:
            lsb = m & -m
            self.trail_probability[lsb.bit_length() - 1] = 1.0
            m ^= lsb

        passable = ALL_CELLS_MASK & ~(obs.obstacles | self.remembered_trails | (1 << obs.my_pos))
        if obs.placed_bomb_cell is not None:
            passable &= ~(1 << obs.placed_bomb_cell)

        # 3. Global bomb pickup / placement deductions
        opp_picked_bomb_prev = (
            self.prev_pickup_active
            and obs.bomb_pickup_pos is None
            and obs.bomb_owner == -obs.my_player
            and obs.placed_bomb_cell is None
        )
        if opp_picked_bomb_prev:
            self.opp_has_bomb = True

        opp_placed_bomb_prev = (
            obs.placed_bomb_cell is not None
            and obs.placed_bomb_placed_turn == obs.turn - 1
            and obs.my_bomb_countdown is None
        )
        if opp_placed_bomb_prev:
            self.opp_has_bomb = False

        if obs.opp_pos is not None:
            # Exact inverse-path trail reconstruction when opponent reappears after 1..4 hidden turns
            k = obs.turn - self.last_seen_turn
            if self.last_seen_opp_pos is not None and 2 <= k <= 5 and self.hidden_turns >= 1:
                recon_passable = ALL_CELLS_MASK & ~(obs.obstacles | self.remembered_trails)
                self._fwd[0] = 1 << self.last_seen_opp_pos
                for step in range(1, k + 1):
                    self._fwd[step] = bitboard_dilate(self._fwd[step - 1]) & recon_passable
                self._bwd[k] = 1 << obs.opp_pos
                for step in range(k - 1, -1, -1):
                    self._bwd[step] = bitboard_dilate(self._bwd[step + 1]) & recon_passable

                # Origin square was definitely vacated as a trail
                self.remembered_trails |= 1 << self.last_seen_opp_pos
                self.trail_probability[self.last_seen_opp_pos] = 1.0
                for step in range(1, k):
                    layer = self._fwd[step] & self._bwd[step]
                    if not layer:
                        continue
                    cnt = layer.bit_count()
                    if cnt == 1:
                        self.remembered_trails |= layer
                        self.trail_probability[layer.bit_length() - 1] = 1.0
                    else:
                        boost = min(0.95, 1.0 / cnt)
                        lm = layer
                        while lm:
                            lsb = lm & -lm
                            sq = lsb.bit_length() - 1
                            if boost > self.trail_probability[sq]:
                                self.trail_probability[sq] = boost
                            lm ^= lsb
                passable &= ~self.remembered_trails

            self.opp_belief_mask = 1 << obs.opp_pos
            self.opp_probs[0:81] = self._zeros
            self.opp_probs[obs.opp_pos] = 1.0
            self.last_seen_opp_pos = obs.opp_pos
            self.last_seen_turn = obs.turn
            self.hidden_turns = 0
            if obs.turn > 1 and obs.opp_pos == CENTER_CELL and self.prev_pickup_active:
                self.opp_has_bomb = True
        elif obs.turn <= 1 or self.opp_belief_mask == 0:
            self.opp_belief_mask = 1 << obs.opp_start_pos
            self.opp_probs[0:81] = self._zeros
            self.opp_probs[obs.opp_start_pos] = 1.0
            self.hidden_turns = 0
        else:
            self.hidden_turns += 1
            if opp_placed_bomb_prev and obs.placed_bomb_cell is not None:
                # Opponent stayed at placed_bomb_cell last turn, so is at placed_bomb_cell now
                self.opp_belief_mask = 1 << obs.placed_bomb_cell
                self.opp_probs[0:81] = self._zeros
                self.opp_probs[obs.placed_bomb_cell] = 1.0
            elif opp_picked_bomb_prev:
                # Opponent stepped onto CENTER_CELL last turn, so is at CENTER_CELL now
                new_mask = (1 << CENTER_CELL) & passable & ~obs.visible_mask
                self.opp_belief_mask = new_mask or (passable & ~obs.visible_mask)
                self.opp_probs[0:81] = self._zeros
                self._normalize_probs(self.opp_belief_mask)
            else:
                # Zero-allocation behavioral transition priors conditioned on ~obs.visible_mask
                next_probs = self._next_probs
                next_probs[0:81] = self._zeros
                pickup_active = obs.bomb_pickup_pos == CENTER_CELL
                cond_mask = passable & ~obs.visible_mask
                m = self.opp_belief_mask
                while m:
                    lsb = m & -m
                    u = lsb.bit_length() - 1
                    m ^= lsb
                    p_u = self.opp_probs[u]
                    if p_u <= 0.0:
                        continue
                    neigh = NEIGHBOR_MASKS[u] & cond_mask
                    if not neigh:
                        continue
                    n_cnt = 0
                    w_sum = 0.0
                    nm = neigh
                    u_d = chebyshev_dist(u, CENTER_CELL) if pickup_active else 0
                    while nm:
                        n_lsb = nm & -nm
                        v = n_lsb.bit_length() - 1
                        nm ^= n_lsb
                        deg_v = (NEIGHBOR_MASKS[v] & passable).bit_count()
                        trail_pen = 1.0 - 0.6 * self.trail_probability[v]
                        if trail_pen < 0.25:
                            trail_pen = 0.25
                        w_v = (1.0 + 0.30 * deg_v) * trail_pen
                        if pickup_active and chebyshev_dist(v, CENTER_CELL) < u_d:
                            w_v += 0.85
                        self._v_buf[n_cnt] = v
                        self._w_buf[n_cnt] = w_v
                        w_sum += w_v
                        n_cnt += 1
                    if w_sum > 0.0:
                        inv_w = p_u / w_sum
                        for i in range(n_cnt):
                            next_probs[self._v_buf[i]] += self._w_buf[i] * inv_w

                dilated = bitboard_dilate(self.opp_belief_mask) & cond_mask
                if dilated == 0:
                    dilated = cond_mask
                self.opp_belief_mask = dilated
                self.opp_probs, self._next_probs = next_probs, self.opp_probs
                self._normalize_probs(self.opp_belief_mask)

        self.opp_model.observe(obs, self.prev_pickup_active)
        self.prev_pickup_active = (obs.bomb_pickup_pos == CENTER_CELL)
        self.turn = obs.turn
        return self.opp_belief_mask, self.remembered_trails


def _simulate_simultaneous_step(
    state: IsolationArenaState,
    my_player: int,
    my_act: Action,
    opp_act: Action,
) -> IsolationArenaState:
    """Apply simultaneous (my_act, opp_act) onto a cloned IsolationArenaState."""
    pos_a, pos_b = state.pos_a, state.pos_b
    trails = state.trails
    bomb_owner = state.bomb_owner
    bomb_pickup = state.bomb_pickup_active
    pb_cell = state.placed_bomb_cell
    pb_owner = state.placed_bomb_owner
    pb_placed = state.placed_bomb_placed_turn
    pb_blast = state.placed_bomb_blast_turn
    turn = state.turn
    winner = state._winner

    act_a = my_act if my_player == 1 else opp_act
    act_b = opp_act if my_player == 1 else my_act

    kind_a, val_a = act_a
    kind_b, val_b = act_b

    if kind_a == "move" and kind_b == "move" and val_a == val_b:
        trails |= 1 << val_a
        if bomb_pickup and val_a == CENTER_CELL:
            bomb_pickup = False
    else:
        if kind_a == "move":
            trails |= 1 << pos_a
            pos_a = val_a
            if bomb_pickup and pos_a == CENTER_CELL:
                bomb_pickup = False
                bomb_owner = 1
        if kind_b == "move":
            trails |= 1 << pos_b
            pos_b = val_b
            if bomb_pickup and pos_b == CENTER_CELL:
                bomb_pickup = False
                bomb_owner = -1

    if kind_a == "bomb":
        bomb_owner = 0
        pb_cell = pos_a
        pb_owner = 1
        pb_placed = turn
        pb_blast = turn + val_a
    if kind_b == "bomb":
        bomb_owner = 0
        pb_cell = pos_b
        pb_owner = -1
        pb_placed = turn
        pb_blast = turn + val_b

    if pb_cell >= 0 and pb_blast >= 0 and turn == pb_blast:
        bmask = BLAST_MASKS[pb_cell]
        trails &= ~bmask
        a_hit = bool(bmask & (1 << pos_a))
        b_hit = bool(bmask & (1 << pos_b))
        pb_cell = -1
        pb_owner = 0
        pb_placed = -1
        pb_blast = -1
        if a_hit and b_hit:
            winner = 0
        elif a_hit:
            winner = -1
        elif b_hit:
            winner = 1

    nxt = IsolationArenaState(
        turn=turn + 1,
        pos_a=pos_a,
        pos_b=pos_b,
        obstacles=state.obstacles,
        trails=trails,
        bomb_owner=bomb_owner,
        bomb_pickup_active=bomb_pickup,
        placed_bomb_cell=pb_cell,
        placed_bomb_owner=pb_owner,
        placed_bomb_placed_turn=pb_placed,
        placed_bomb_blast_turn=pb_blast,
        player=my_player,
        winner=winner,
        my_player=my_player,
    )
    if nxt._winner is None:
        can_a = (NEIGHBOR_MASKS[pos_a] & ~nxt._blocked_for(1)) != 0
        can_b = (NEIGHBOR_MASKS[pos_b] & ~nxt._blocked_for(-1)) != 0
        if not can_a and not can_b:
            nxt._winner = 0
        elif not can_a:
            nxt._winner = -1
        elif not can_b:
            nxt._winner = 1
    return nxt


class IsolationMasterAgent(BaseAgent):
    """Competition-grade Isolation Arena agent: Belief Tracking + ID Simultaneous Search + Memory."""

    name: str = "IsolationMaster"

    def __init__(
        self,
        name: str = "IsolationMaster",
        max_depth: int = 6,
        tt_capacity: int = 100_000,
        memory: Optional[ExperienceMemory] = None,
    ) -> None:
        self.name = name
        self.max_depth = max_depth
        self.tt_capacity = tt_capacity
        self.memory = memory if memory is not None else ExperienceMemory()
        self.belief = BeliefTracker()
        self._tt: OrderedDict[Hashable, tuple[int, int, float, Any]] = OrderedDict()
        self._nodes: int = 0
        self._deadline: float = 0.0
        self._match_history: list[tuple[Hashable, Any, int]] = []
        rng = random.Random(0xA61A710)
        self._zpos_a = tuple(rng.getrandbits(64) for _ in range(81))
        self._zpos_b = tuple(rng.getrandbits(64) for _ in range(81))
        self._ztrail = tuple(rng.getrandbits(64) for _ in range(81))
        self._zobstacles = tuple(rng.getrandbits(64) for _ in range(81))
        self._zowner = tuple(rng.getrandbits(64) for _ in range(3))
        self._zpickup = tuple(rng.getrandbits(64) for _ in range(2))
        self._zpb_owner = tuple(rng.getrandbits(64) for _ in range(3))
        self._zpb_cell = tuple(rng.getrandbits(64) for _ in range(82))
        self._zpb_placed = tuple(rng.getrandbits(64) for _ in range(257))
        self._zpb_blast = tuple(rng.getrandbits(64) for _ in range(257))
        self._zturn = tuple(rng.getrandbits(64) for _ in range(257))
        self._zplayer = {1: rng.getrandbits(64), -1: rng.getrandbits(64)}
        self._killers: dict[tuple[int, int], tuple[int, int]] = {}
        self._history: list[list[int]] = [[0] * 87, [0] * 87]
        self._chamber_cache: dict[tuple[int, int, int], int] = {}
        self._chamber_nodes = 0
        self._aspiration_failed = False
        self.last_search = SearchMetrics(engine="isolation-id")

    def reset(self) -> None:
        self.belief.reset()
        self._tt.clear()
        self._match_history.clear()
        self._killers.clear()
        self._history = [[0] * 87, [0] * 87]
        self._chamber_cache.clear()

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        combined = history if history else self._match_history
        if combined and self.memory is not None:
            self.memory.record_game(combined, winner=winner, my_player=my_player)
        self._match_history.clear()

    def _remember_action(
        self, state: IsolationArenaState, action: Action, my_player: int
    ) -> None:
        """Record both exact visible states and reusable local patterns for every route."""
        my_pos = state.pos_a if my_player == 1 else state.pos_b
        opp_pos = state.pos_b if my_player == 1 else state.pos_a
        opp_visible = (
            bool(VIEW_MASKS[my_pos] & (1 << opp_pos)) or state.turn == 1
        )
        if opp_visible:
            self._match_history.append((state.state_key(), action, my_player))
        p_key, p_act = canonical_local_pattern(
            my_pos,
            state.obstacles,
            state.trails,
            state.placed_bomb_cell,
            opp_pos if opp_visible else None,
            action,
        )
        self._match_history.append((p_key, p_act, my_player))

    def _is_proven_local_mistake(self, key: Hashable, action: Any) -> bool:
        """Require >=2 pure-loss games before hard-banning an abstract 5x5 local pattern."""
        bucket = self.memory._table.get(repr(key))
        if not bucket:
            return False
        st = bucket.get(str(action)) or bucket.get(repr(action))
        if st is None:
            return False
        return st.wins == 0 and st.draws == 0 and st.losses >= 2 and st.penalty >= 30.0

    def _learned_pattern_bias(self, key: Hashable, action: Any) -> float:
        """Return caution signal for proven (>=2 loss) D4 local patterns without noisy 1-loss over-banning."""
        bucket = self.memory._table.get(repr(key))
        if not bucket:
            return 0.0
        st = bucket.get(str(action)) or bucket.get(repr(action))
        if st is None:
            return 0.0
        if st.wins == 0 and st.draws == 0 and st.losses >= 2:
            return -35.0
        if st.wins == 0 and st.draws == 0 and st.losses == 1:
            # One logged loss is a caution signal, not a hard ban. Fatal and
            # late-game mistakes carry more weight than an ordinary loss.
            return -min(18.0, 7.0 + st.penalty * 0.25)
        bias = st.score_bias()
        return max(-12.0, bias * 1.5) if bias < 0.0 else min(1.5, bias * 0.08)

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

    @staticmethod
    def _action_id(action: Action) -> int:
        return action[1] if action[0] == "move" else 80 + max(0, min(6, action[1]))

    @staticmethod
    def _xor_bits(mask: int, table: tuple[int, ...]) -> int:
        value = 0
        while mask:
            bit = mask & -mask
            value ^= table[bit.bit_length() - 1]
            mask ^= bit
        return value

    def _zobrist_raw(
        self, pos_a: int, pos_b: int, obstacles: int, trails: int,
        bomb_owner: int, bomb_pickup: bool, pb_cell: int, pb_owner: int,
        pb_placed: int, pb_blast: int, turn: int, player: int,
    ) -> int:
        return (
            self._zpos_a[pos_a] ^ self._zpos_b[pos_b]
            ^ self._xor_bits(obstacles, self._zobstacles)
            ^ self._xor_bits(trails, self._ztrail)
            ^ self._zowner[bomb_owner + 1] ^ self._zpickup[int(bomb_pickup)]
            ^ self._zpb_cell[pb_cell + 1] ^ self._zpb_owner[pb_owner + 1]
            ^ self._zpb_placed[pb_placed + 1] ^ self._zpb_blast[pb_blast + 1]
            ^ self._zturn[turn] ^ self._zplayer[player]
        )

    def _zobrist_child(
        self, key: int, old_a: int, old_b: int, old_trails: int,
        old_owner: int, old_pickup: bool, old_cell: int, old_pb_owner: int,
        old_placed: int, old_blast: int, old_turn: int, new_a: int,
        new_b: int, new_trails: int, new_owner: int, new_pickup: bool,
        new_cell: int, new_pb_owner: int, new_placed: int, new_blast: int,
        new_turn: int,
    ) -> int:
        key ^= self._zpos_a[old_a] ^ self._zpos_a[new_a]
        key ^= self._zpos_b[old_b] ^ self._zpos_b[new_b]
        key ^= self._xor_bits(old_trails ^ new_trails, self._ztrail)
        key ^= self._zowner[old_owner + 1] ^ self._zowner[new_owner + 1]
        key ^= self._zpickup[int(old_pickup)] ^ self._zpickup[int(new_pickup)]
        key ^= self._zpb_cell[old_cell + 1] ^ self._zpb_cell[new_cell + 1]
        key ^= self._zpb_owner[old_pb_owner + 1] ^ self._zpb_owner[new_pb_owner + 1]
        key ^= self._zpb_placed[old_placed + 1] ^ self._zpb_placed[new_placed + 1]
        key ^= self._zpb_blast[old_blast + 1] ^ self._zpb_blast[new_blast + 1]
        key ^= self._zturn[old_turn] ^ self._zturn[new_turn]
        return key

    def _order_actions(self, actions: list[Action], depth: int, player: int) -> None:
        killers = self._killers.get((depth, player), ())
        history = self._history[0 if player == 1 else 1]
        actions.sort(key=lambda a: (self._action_id(a) in killers, history[self._action_id(a)]), reverse=True)

    def _record_cutoff(self, depth: int, player: int, action: Action) -> None:
        aid = self._action_id(action)
        key = (depth, player)
        old = self._killers.get(key, ())
        if not old or old[0] != aid:
            self._killers[key] = (aid, old[0] if old else -1)
        hist = self._history[0 if player == 1 else 1]
        hist[aid] = min(1_000_000, hist[aid] + depth * depth)

    def _solve_chamber_exact(self, start: int, component: int) -> int:
        cells = [i for i in range(81) if component & (1 << i)]
        if len(cells) > 28 or start not in cells:
            return 0
        index = {cell: i for i, cell in enumerate(cells)}
        adj = [0] * len(cells)
        for i, cell in enumerate(cells):
            m = NEIGHBOR_MASKS[cell] & component
            while m:
                bit = m & -m
                adj[i] |= 1 << index[bit.bit_length() - 1]
                m ^= bit
        full = (1 << len(cells)) - 1

        def visit(at: int, seen: int) -> int:
            key = (component, at, seen)
            cached = self._chamber_cache.get(key)
            if cached is not None:
                return cached
            self._chamber_nodes += 1
            if (self._chamber_nodes & 127) == 0:
                self._check_time()
            if seen == full:
                return 1
            opts = adj[at] & ~seen
            best = 1
            while opts:
                bit = opts & -opts
                opts ^= bit
                best = max(best, 1 + visit(bit.bit_length() - 1, seen | bit))
                if best == len(cells):
                    break
            self._chamber_cache[key] = best
            return best

        return visit(index[start], 1 << index[start])

    def _exact_disconnected_score(
        self, pos_a: int, pos_b: int, obstacles: int, trails: int,
        bomb_owner: int, bomb_pickup: bool, pb_cell: int, pb_owner: int,
        pb_placed: int, pb_blast: int, player: int,
    ) -> Optional[float]:
        if bomb_owner or bomb_pickup or pb_cell >= 0 or pb_blast >= 0:
            return None
        blocked = obstacles | trails
        ca = flood_fill_component(1 << pos_a, (ALL_CELLS_MASK & ~blocked & ~(1 << pos_b)) | (1 << pos_a))
        cb = flood_fill_component(1 << pos_b, (ALL_CELLS_MASK & ~blocked & ~(1 << pos_a)) | (1 << pos_b))
        if ca & cb:
            return None
        m = ca
        while m:
            bit = m & -m
            if NEIGHBOR_MASKS[bit.bit_length() - 1] & cb:
                return None
            m ^= bit
        if ca.bit_count() > 28 or cb.bit_count() > 28:
            return None
        a_len = self._solve_chamber_exact(pos_a, ca)
        b_len = self._solve_chamber_exact(pos_b, cb)
        diff = a_len - b_len if player == 1 else b_len - a_len
        return WIN_SCORE * 0.95 + diff if diff > 0 else (-WIN_SCORE * 0.95 + diff if diff < 0 else 0.0)

    def _store_tt(
        self,
        key: Hashable,
        depth: int,
        flag: int,
        value: float,
        best_act: Any,
    ) -> None:
        if self.tt_capacity <= 0:
            return
        old = self._tt.get(key)
        if old is not None:
            if depth >= old[0]:
                self._tt[key] = (depth, flag, value, best_act)
            self._tt.move_to_end(key)
            return
        if len(self._tt) >= self.tt_capacity:
            victim = min(islice(self._tt.keys(), 16), key=lambda k: self._tt[k][0])
            del self._tt[victim]
        self._tt[key] = (depth, flag, value, best_act)

    def choose_action_from_obs(
        self,
        obs: IsolationObservation,
        valid_actions: Optional[list[Action]] = None,
        time_limit: float = 3.4,
    ) -> Action:
        """Choose the best action directly from a fog-of-war IsolationObservation."""
        if self.belief.turn > obs.turn or (self.belief.turn == 0 and obs.turn <= 1):
            self.belief.reset()
        opp_belief_mask, known_trails = self.belief.update(obs)

        if obs.opp_pos is not None:
            rep_opp = obs.opp_pos
        else:
            rep_opp = self.belief.most_likely_opp_pos(fallback=obs.opp_start_pos)

        pos_a = obs.my_pos if obs.my_player == 1 else rep_opp
        pos_b = obs.my_pos if obs.my_player == -1 else rep_opp

        pb_cell = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
        pb_placed = obs.placed_bomb_placed_turn if obs.placed_bomb_placed_turn is not None else -1
        pb_blast = (
            (pb_placed + obs.my_bomb_countdown)
            if (pb_cell >= 0 and pb_placed >= 0 and obs.my_bomb_countdown is not None)
            else -1
        )
        pb_owner = (
            obs.my_player
            if obs.my_bomb_countdown is not None
            else (-obs.my_player if pb_cell >= 0 else 0)
        )
        eff_bomb_owner = obs.bomb_owner
        if eff_bomb_owner == 0 and self.belief.opp_has_bomb and not obs.i_have_bomb:
            eff_bomb_owner = -obs.my_player

        state = IsolationArenaState(
            turn=obs.turn,
            pos_a=pos_a,
            pos_b=pos_b,
            obstacles=obs.obstacles,
            trails=known_trails,
            bomb_owner=eff_bomb_owner,
            bomb_pickup_active=(obs.bomb_pickup_pos is not None),
            placed_bomb_cell=pb_cell,
            placed_bomb_owner=pb_owner,
            placed_bomb_placed_turn=pb_placed,
            placed_bomb_blast_turn=pb_blast,
            player=obs.my_player,
            winner=obs.winner,
            opp_belief_mask=opp_belief_mask,
            my_player=obs.my_player,
        )
        return self.choose_action(state, valid_actions=valid_actions, time_limit=time_limit)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.4,
    ) -> Any:
        start = time.perf_counter()
        self._nodes = 0
        completed_depth = 0
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            if isinstance(state, IsolationArenaState):
                self._remember_action(state, actions[0], state.current_player())
            self.last_search = SearchMetrics(
                engine="isolation-id", nodes=0, completed_depth=0, iterations=0,
                elapsed_seconds=time.perf_counter() - start,
            )
            return actions[0]

        if not isinstance(state, IsolationArenaState):
            return actions[0]

        budget = min(0.05, max(0.015, time_limit * 0.12)) if time_limit <= 0.5 else max(0.02, time_limit - min(0.15, max(0.05, time_limit * 0.05)))
        self._deadline = start + max(0.01, budget - min(0.18, budget * 0.08))

        my_player = state.current_player()
        my_pos = state.pos_a if my_player == 1 else state.pos_b
        opp_pos = state.pos_b if my_player == 1 else state.pos_a
        opp_visible = (VIEW_MASKS[my_pos] & (1 << opp_pos)) != 0 or state.turn == 1

        # 1. Tactical bomb check (forced 3x3 trap or survival wall-break)
        bomb_actions = [a for a in actions if a[0] == "bomb"]
        move_actions = [a for a in actions if a[0] == "move"]

        best_bomb_act: Optional[Action] = None
        best_bomb_score = -1e18
        if bomb_actions:
            res = best_bomb_countdown(state, my_player)
            if res is not None:
                best_cd, b_score = res
                cand_b = ("bomb", best_cd)
                if cand_b in bomb_actions:
                    best_bomb_act = cand_b
                    best_bomb_score = b_score

        if best_bomb_act is not None and best_bomb_score >= 120.0:
            self._remember_action(state, best_bomb_act, my_player)
            self.last_search = SearchMetrics(
                engine="isolation-bomb-trap", nodes=1, completed_depth=1, iterations=1,
                elapsed_seconds=time.perf_counter() - start,
            )
            return best_bomb_act

        if not move_actions:
            chosen = best_bomb_act if best_bomb_act is not None else actions[0]
            self._remember_action(state, chosen, my_player)
            return chosen

        # 2. Avoid active own/opponent bomb blasts AND known ExperienceMemory mistakes
        root_key = state.state_key()
        safe_moves = list(move_actions)
        if state.placed_bomb_cell >= 0:
            blast_mask = BLAST_MASKS[state.placed_bomb_cell]
            if state.placed_bomb_blast_turn >= 0:
                turns_left = state.placed_bomb_blast_turn - state.turn
                if turns_left <= 0:
                    outside_blast = [a for a in safe_moves if not (blast_mask & (1 << a[1]))]
                    if outside_blast:
                        safe_moves = outside_blast
                elif turns_left == 1:
                    blocked_now = state._blocked_for(my_player) | (1 << my_pos)
                    escapable = [
                        a
                        for a in safe_moves
                        if not (blast_mask & (1 << a[1]))
                        or (NEIGHBOR_MASKS[a[1]] & ~blocked_now & ~blast_mask) != 0
                    ]
                    if escapable:
                        safe_moves = escapable
            else:
                cb_mask = counter_bomb_safe_moves(state, my_player)
                if cb_mask:
                    cb_safe = [a for a in safe_moves if (cb_mask & (1 << a[1]))]
                    if cb_safe:
                        safe_moves = cb_safe
                elif state.turn >= state.placed_bomb_placed_turn + 2:
                    outside_blast = [a for a in safe_moves if not (blast_mask & (1 << a[1]))]
                    if outside_blast:
                        safe_moves = outside_blast

        opp_vis_for_pat = opp_pos if opp_visible else None
        if self.memory._table:
            non_mistake: list[Action] = []
            for a in safe_moves:
                if opp_visible and self.memory.is_known_mistake(root_key, a):
                    continue
                p_key, p_act = canonical_local_pattern(
                    my_pos,
                    state.obstacles,
                    state.trails,
                    state.placed_bomb_cell,
                    opp_vis_for_pat,
                    a,
                )
                if not self._is_proven_local_mistake(p_key, p_act):
                    non_mistake.append(a)
            if non_mistake:
                safe_moves = non_mistake

        search_moves = state.order_actions(safe_moves)

        contest_pickup = should_contest_bomb_pickup(state, my_player)
        if contest_pickup:
            center_exits = (
                NEIGHBOR_MASKS[CENTER_CELL] & ~state._blocked_for(my_player) & ~(1 << my_pos)
            ).bit_count()
            if center_exits <= 1:
                contest_pickup = False

        if opp_visible:
            # Simultaneous Iterative Deepening Search (all legal moves + bombs)
            opp_moves_mask = NEIGHBOR_MASKS[opp_pos] & ~state._blocked_for(-my_player)
            opp_actions: list[Action] = []
            m = opp_moves_mask
            while m:
                lsb = m & -m
                opp_actions.append(("move", lsb.bit_length() - 1))
                m ^= lsb
            if state.bomb_owner == -my_player and state.placed_bomb_cell < 0:
                for cd in (2, 3, 4, 5):
                    opp_actions.append(("bomb", cd))
            if not opp_actions:
                self._remember_action(state, search_moves[0], my_player)
                return search_moves[0]

            root_actions = list(search_moves)
            for ba in bomb_actions:
                if ba not in root_actions:
                    root_actions.append(ba)

            eff_max_depth = max(self.max_depth, 4) if (len(root_actions) <= 4 or len(opp_actions) <= 4) else min(self.max_depth, 6)
            best_action = root_actions[0]
            best_value = -1e18

            for depth in range(1, eff_max_depth + 1):
                if time.perf_counter() >= self._deadline:
                    break
                if depth >= 4 and (time.perf_counter() - start) > 0.55 * budget and len(root_actions) > 4:
                    break
                try:
                    window = max(50.0, abs(best_value) * 0.08) if completed_depth else 1e18
                    root_a = best_value - window if completed_depth else -1e18
                    root_b = best_value + window if completed_depth else 1e18
                    self._aspiration_failed = False
                    cur_best, cur_val = self._search_simultaneous_root(
                        state, my_player, root_actions, opp_actions, depth, contest_pickup, root_a, root_b
                    )
                    if completed_depth and self._aspiration_failed:
                        cur_best, cur_val = self._search_simultaneous_root(
                            state, my_player, root_actions, opp_actions, depth, contest_pickup, -1e18, 1e18
                        )
                    best_action = cur_best
                    best_value = cur_val
                    completed_depth = depth
                    root_actions = [best_action] + [a for a in root_actions if a != best_action]
                    if best_value >= WIN_SCORE * 0.9:
                        break
                except _SearchTimeout:
                    break
        else:
            # Multi-hypothesis Bayesian fog-of-war + 3-ply survival search
            hypotheses = self.belief.top_k_opponent_cells(4)
            if not hypotheses:
                hypotheses = [(opp_pos, 1.0)]
            best_action = search_moves[0]
            best_value = -1e18
            for act in search_moves:
                sc = self._eval_fog_move(state, my_player, act[1], hypotheses)
                if sc > best_value:
                    best_value, best_action = sc, act
            for depth in range(1, min(4, self.max_depth) + 1):
                try:
                    if time.perf_counter() >= self._deadline:
                        break
                    best_action, best_value = self._search_fog_root(
                        state, my_player, search_moves, hypotheses, depth, contest_pickup
                    )
                    completed_depth = depth
                    search_moves = [best_action] + [a for a in search_moves if a != best_action]
                except _SearchTimeout:
                    break

        if best_bomb_act is not None and best_bomb_score > 45.0:
            bomb_bias = 0.0
            if self.memory._table:
                p_key, p_act = canonical_local_pattern(
                    my_pos,
                    state.obstacles,
                    state.trails,
                    state.placed_bomb_cell,
                    opp_vis_for_pat,
                    best_bomb_act,
                )
                bomb_bias = self._learned_pattern_bias(p_key, p_act)
            if best_value < 130.0 + bomb_bias:
                best_action = best_bomb_act

        self._remember_action(state, best_action, my_player)

        self.last_search = SearchMetrics(
            engine="isolation-id",
            nodes=self._nodes,
            completed_depth=completed_depth,
            iterations=completed_depth,
            elapsed_seconds=time.perf_counter() - start,
        )
        return best_action

    def _search_simultaneous_root(
        self,
        state: IsolationArenaState,
        my_player: int,
        my_moves: list[Action],
        opp_moves: list[Action],
        depth: int,
        contest_pickup: bool,
        alpha: float = -1e18,
        beta: float = 1e18,
    ) -> tuple[Action, float]:
        """Evaluate root simultaneous payoff matrix with zero-allocation depth-`depth` lookahead."""
        best_act = my_moves[0]
        best_row_score = -1e18
        alpha_bound, beta_bound = alpha, beta
        root_key = state.state_key()
        worst_w, vor_scale = self.belief.opp_model.profile()
        avg_w = 1.0 - worst_w

        for my_act in my_moves:
            self._check_time()
            row_vals: list[float] = []
            for opp_act in opp_moves:
                self._check_time()
                nxt = _simulate_simultaneous_step(state, my_player, my_act, opp_act)
                self._nodes += 1
                if nxt._winner is not None or depth <= 1:
                    val = evaluate_raw_state(
                        nxt.pos_a,
                        nxt.pos_b,
                        nxt.obstacles,
                        nxt.trails,
                        nxt.bomb_owner,
                        nxt.bomb_pickup_active,
                        nxt.placed_bomb_cell,
                        nxt.placed_bomb_placed_turn,
                        nxt.placed_bomb_blast_turn,
                        nxt.turn,
                        nxt._winner,
                        my_player,
                        vor_scale=vor_scale,
                    )
                else:
                    val = self._alphabeta_raw(
                        nxt.pos_a,
                        nxt.pos_b,
                        nxt.obstacles,
                        nxt.trails,
                        nxt.bomb_owner,
                        nxt.bomb_pickup_active,
                        nxt.placed_bomb_cell,
                        nxt.placed_bomb_owner,
                        nxt.placed_bomb_placed_turn,
                        nxt.placed_bomb_blast_turn,
                        nxt.turn,
                        my_player,
                        depth - 1,
                        alpha,
                        beta,
                        vor_scale,
                        self._zobrist_raw(
                            nxt.pos_a, nxt.pos_b, nxt.obstacles, nxt.trails,
                            nxt.bomb_owner, nxt.bomb_pickup_active,
                            nxt.placed_bomb_cell, nxt.placed_bomb_owner,
                            nxt.placed_bomb_placed_turn, nxt.placed_bomb_blast_turn,
                            nxt.turn, my_player,
                        ),
                    )
                row_vals.append(val)

            avg = sum(row_vals) / len(row_vals)
            worst = min(row_vals)
            row_score = worst_w * worst + avg_w * avg
            if contest_pickup and my_act[1] == CENTER_CELL:
                row_score += 24.0
            if self.belief.opp_model.mirror_events >= 2 and my_act[0] == "move":
                mr, mc = divmod(my_act[1], 9)
                if my_player == 1:
                    row_score += 0.05 * (mr - 4) + 0.02 * (mc - 4)
                else:
                    row_score += 0.05 * (mc - 4) - 0.02 * (mr - 4)
            if self.memory._table:
                opp_visible_r = (
                    (VIEW_MASKS[state.pos_a if my_player == 1 else state.pos_b] & (1 << (state.pos_b if my_player == 1 else state.pos_a))) != 0
                    or state.turn == 1
                )
                if opp_visible_r:
                    row_score += self.memory.get_bias(root_key, my_act) * 0.0001
                p_k, p_a = canonical_local_pattern(
                    state.pos_a if my_player == 1 else state.pos_b,
                    state.obstacles,
                    state.trails,
                    state.placed_bomb_cell,
                    (state.pos_b if my_player == 1 else state.pos_a) if opp_visible_r else None,
                    my_act,
                )
                if abs(row_score) < WIN_SCORE * 0.9:
                    row_score += self._learned_pattern_bias(p_k, p_a)

            if row_score > best_row_score:
                best_row_score = row_score
                best_act = my_act
            if row_score <= alpha_bound or row_score >= beta_bound:
                self._aspiration_failed = True
            alpha = max(alpha, row_score)

        return best_act, best_row_score

    def _search_fog_root(
        self, state: IsolationArenaState, my_player: int, my_moves: list[Action],
        hypotheses: list[tuple[int, float]], depth: int, contest_pickup: bool,
    ) -> tuple[Action, float]:
        ranked = [(max(0.0, weight), cell) for cell, weight in hypotheses[:6]]
        total_weight = sum(weight for weight, _ in ranked) or 1.0
        best_action, best_score = my_moves[0], -1e18
        for my_action in my_moves:
            self._check_time()
            weighted, hidden_worst = 0.0, 1e18
            for weight, hidden_pos in ranked:
                pos_a = state.pos_a if my_player == 1 else hidden_pos
                pos_b = hidden_pos if my_player == 1 else state.pos_b
                hstate = IsolationArenaState(
                    turn=state.turn, pos_a=pos_a, pos_b=pos_b, obstacles=state.obstacles,
                    trails=state.trails, bomb_owner=state.bomb_owner,
                    bomb_pickup_active=state.bomb_pickup_active,
                    placed_bomb_cell=state.placed_bomb_cell,
                    placed_bomb_owner=state.placed_bomb_owner,
                    placed_bomb_placed_turn=state.placed_bomb_placed_turn,
                    placed_bomb_blast_turn=state.placed_bomb_blast_turn,
                    player=my_player, winner=None, my_player=my_player,
                )
                opp_pos = pos_b if my_player == 1 else pos_a
                opp_mask = NEIGHBOR_MASKS[opp_pos] & ~hstate._blocked_for(-my_player)
                vals = []
                while opp_mask:
                    self._check_time()
                    bit = opp_mask & -opp_mask
                    opp_mask ^= bit
                    opp_act = ("move", bit.bit_length() - 1)
                    child = _simulate_simultaneous_step(hstate, my_player, my_action, opp_act)
                    self._nodes += 1
                    if child._winner is not None or depth <= 1:
                        value = evaluate_raw_state(
                            child.pos_a, child.pos_b, child.obstacles, child.trails,
                            child.bomb_owner, child.bomb_pickup_active, child.placed_bomb_cell,
                            child.placed_bomb_placed_turn, child.placed_bomb_blast_turn,
                            child.turn, child._winner, my_player, vor_scale=10.0,
                        )
                    else:
                        child_hash = self._zobrist_raw(
                            child.pos_a, child.pos_b, child.obstacles, child.trails,
                            child.bomb_owner, child.bomb_pickup_active, child.placed_bomb_cell,
                            child.placed_bomb_owner, child.placed_bomb_placed_turn,
                            child.placed_bomb_blast_turn, child.turn, my_player,
                        )
                        value = self._alphabeta_raw(
                            child.pos_a, child.pos_b, child.obstacles, child.trails,
                            child.bomb_owner, child.bomb_pickup_active, child.placed_bomb_cell,
                            child.placed_bomb_owner, child.placed_bomb_placed_turn,
                            child.placed_bomb_blast_turn, child.turn, my_player,
                            depth - 1, -1e18, 1e18, 10.0, child_hash,
                        )
                    vals.append(value)
                hypo_value = min(vals) * 0.65 + sum(vals) / len(vals) * 0.35 if vals else WIN_SCORE * 0.9
                weighted += weight * hypo_value
                hidden_worst = min(hidden_worst, hypo_value)
            score = hidden_worst * 0.65 + weighted / total_weight * 0.35
            if contest_pickup and my_action[1] == CENTER_CELL:
                score += 24.0
            if abs(score) < WIN_SCORE * 0.9 and self.memory._table:
                p_k, p_a = canonical_local_pattern(
                    state.pos_a if my_player == 1 else state.pos_b,
                    state.obstacles,
                    state.trails,
                    state.placed_bomb_cell,
                    None,
                    my_action,
                )
                score += self._learned_pattern_bias(p_k, p_a)
            if score > best_score:
                best_action, best_score = my_action, score
        return best_action, best_score

    def _alphabeta_sim(
        self,
        state: IsolationArenaState,
        my_player: int,
        depth: int,
        alpha: float,
        beta: float,
    ) -> float:
        return self._alphabeta_raw(
            state.pos_a,
            state.pos_b,
            state.obstacles,
            state.trails,
            state.bomb_owner,
            state.bomb_pickup_active,
            state.placed_bomb_cell,
            state.placed_bomb_owner,
            state.placed_bomb_placed_turn,
            state.placed_bomb_blast_turn,
            state.turn,
            my_player,
            depth,
            alpha,
            beta,
            12.0,
        )

    @staticmethod
    def _select_simultaneous_actions(
        pos: int,
        other_pos: int,
        obstacles: int,
        trails: int,
        bomb_owner: int,
        bomb_pickup: bool,
        pb_cell: int,
        player: int,
        limit: int,
        full_matrix: bool,
    ) -> list[Action]:
        """Generate legal actions (moves + bombs) with principled action reduction."""
        pb_mask = (1 << pb_cell) if pb_cell >= 0 else 0
        blocked_base = obstacles | trails | pb_mask
        nmasks = NEIGHBOR_MASKS
        move_mask = nmasks[pos] & ~(blocked_base | (1 << other_pos))

        bomb_acts: list[Action] = []
        if bomb_owner == player and pb_cell < 0:
            if full_matrix:
                bomb_acts = [("bomb", 2), ("bomb", 3), ("bomb", 4), ("bomb", 5)]
            elif chebyshev_dist(pos, other_pos) <= 3 or (nmasks[pos] & ~(blocked_base | (1 << other_pos))).bit_count() <= 2:
                bomb_acts = [("bomb", 2), ("bomb", 3)]

        must_keep: list[Action] = list(bomb_acts)
        mobility: list[tuple[float, Action]] = []
        inv_base = ~blocked_base
        bmask = BLAST_MASKS[pb_cell] if pb_cell >= 0 else 0
        in_blast = bool(bmask & (1 << pos))
        my_exits = move_mask.bit_count()

        m = move_mask
        while m:
            lsb = m & -m
            c = lsb.bit_length() - 1
            m ^= lsb
            act: Action = ("move", c)
            is_pickup = bomb_pickup and c == CENTER_CELL
            crosses_blast = pb_cell >= 0 and (bool(bmask & (1 << c)) != in_blast)
            traps_other = (nmasks[other_pos] & ~(blocked_base | (1 << pos) | (1 << c))) == 0
            if is_pickup or crosses_blast or traps_other or my_exits <= 1:
                must_keep.append(act)
            else:
                score = (nmasks[c] & inv_base).bit_count() * 3.0 + _CELL_CENTRALITY[c]
                mobility.append((score, act))

        if full_matrix or len(must_keep) + len(mobility) <= limit:
            mobility.sort(key=lambda x: x[0], reverse=True)
            return [a for _, a in mobility] + must_keep

        mobility.sort(key=lambda x: x[0], reverse=True)
        rem = max(1, limit - len(must_keep))
        return [a for _, a in mobility[:rem]] + must_keep

    @staticmethod
    def _step_raw(
        pos_a: int,
        pos_b: int,
        obstacles: int,
        trails: int,
        bomb_owner: int,
        bomb_pickup: bool,
        pb_cell: int,
        pb_owner: int,
        pb_placed: int,
        pb_blast: int,
        turn: int,
        my_player: int,
        my_act: Action,
        opp_act: Action,
    ) -> tuple[int, int, int, int, bool, int, int, int, int, Optional[int]]:
        """Compact joint-action transition on bitboard state."""
        act_a, act_b = (my_act, opp_act) if my_player == 1 else (opp_act, my_act)
        kind_a, val_a = act_a
        kind_b, val_b = act_b

        if kind_a == "move" and kind_b == "move" and val_a == val_b:
            trails |= 1 << val_a
            if bomb_pickup and val_a == CENTER_CELL:
                bomb_pickup = False
        else:
            if kind_a == "move":
                trails |= 1 << pos_a
                pos_a = val_a
                if bomb_pickup and pos_a == CENTER_CELL:
                    bomb_pickup = False
                    bomb_owner = 1
            if kind_b == "move":
                trails |= 1 << pos_b
                pos_b = val_b
                if bomb_pickup and pos_b == CENTER_CELL:
                    bomb_pickup = False
                    bomb_owner = -1

        if kind_a == "bomb":
            bomb_owner = 0
            pb_cell = pos_a
            pb_owner = 1
            pb_placed = turn
            pb_blast = turn + val_a
        if kind_b == "bomb":
            bomb_owner = 0
            pb_cell = pos_b
            pb_owner = -1
            pb_placed = turn
            pb_blast = turn + val_b

        winner: Optional[int] = None
        if pb_cell >= 0 and pb_blast >= 0 and turn == pb_blast:
            bmask = BLAST_MASKS[pb_cell]
            trails &= ~bmask
            a_hit = bool(bmask & (1 << pos_a))
            b_hit = bool(bmask & (1 << pos_b))
            pb_cell = -1
            pb_owner = 0
            pb_placed = -1
            pb_blast = -1
            if a_hit and b_hit:
                winner = 0
            elif a_hit:
                winner = -1
            elif b_hit:
                winner = 1

        if winner is None:
            pb_mask = (1 << pb_cell) if pb_cell >= 0 else 0
            base = obstacles | trails | pb_mask
            can_a = (NEIGHBOR_MASKS[pos_a] & ~(base | (1 << pos_b))) != 0
            can_b = (NEIGHBOR_MASKS[pos_b] & ~(base | (1 << pos_a))) != 0
            if not can_a and not can_b:
                winner = 0
            elif not can_a:
                winner = -1
            elif not can_b:
                winner = 1

        return pos_a, pos_b, trails, bomb_owner, bomb_pickup, pb_cell, pb_owner, pb_placed, pb_blast, winner

    def _alphabeta_raw(
        self,
        pos_a: int,
        pos_b: int,
        obstacles: int,
        trails: int,
        bomb_owner: int,
        bomb_pickup: bool,
        pb_cell: int,
        pb_owner: int,
        pb_placed: int,
        pb_blast: int,
        turn: int,
        my_player: int,
        depth: int,
        alpha: float,
        beta: float,
        vor_scale: float,
        zkey: Optional[int] = None,
    ) -> float:
        """Zero-allocation simultaneous minimax with full-action modeling, TT & principled reduction."""
        self._nodes += 1
        if (self._nodes & 127) == 0:
            self._check_time()

        if zkey is None:
            zkey = self._zobrist_raw(
                pos_a, pos_b, obstacles, trails, bomb_owner, bomb_pickup,
                pb_cell, pb_owner, pb_placed, pb_blast, turn, my_player,
            )

        if depth <= 0:
            exact = self._exact_disconnected_score(
                pos_a, pos_b, obstacles, trails, bomb_owner, bomb_pickup,
                pb_cell, pb_owner, pb_placed, pb_blast, my_player,
            )
            if exact is not None:
                return exact
            return evaluate_raw_state(
                pos_a,
                pos_b,
                obstacles,
                trails,
                bomb_owner,
                bomb_pickup,
                pb_cell,
                pb_placed,
                pb_blast,
                turn,
                None,
                my_player,
                vor_scale=vor_scale,
            )

        tt_key = zkey
        tt_entry = self._tt.get(tt_key)
        if tt_entry is not None and tt_entry[0] >= depth:
            _, flag, val, _ = tt_entry
            if flag == _EXACT:
                return val
            if flag == _LOWER:
                alpha = max(alpha, val)
            elif flag == _UPPER:
                beta = min(beta, val)
            if alpha >= beta:
                return val

        my_pos = pos_a if my_player == 1 else pos_b
        opp_pos = pos_b if my_player == 1 else pos_a

        pb_mask = (1 << pb_cell) if pb_cell >= 0 else 0
        blocked_base = obstacles | trails | pb_mask
        my_move_mask = NEIGHBOR_MASKS[my_pos] & ~(blocked_base | (1 << opp_pos))
        opp_move_mask = NEIGHBOR_MASKS[opp_pos] & ~(blocked_base | (1 << my_pos))

        if not my_move_mask and not opp_move_mask:
            return 0.0
        if not my_move_mask:
            return -WIN_SCORE * 0.95
        if not opp_move_mask:
            return WIN_SCORE * 0.95

        full_matrix = depth <= 1 or my_move_mask.bit_count() <= 3 or opp_move_mask.bit_count() <= 3
        my_limit = 6 if depth >= 2 else 8
        opp_limit = 5 if depth >= 2 else 6

        tt_best = tt_entry[3] if tt_entry is not None else None
        my_actions = self._select_simultaneous_actions(
            my_pos, opp_pos, obstacles, trails, bomb_owner, bomb_pickup, pb_cell, my_player, my_limit, full_matrix
        )
        if tt_best is not None and tt_best in my_actions:
            my_actions.remove(tt_best)
            my_actions.insert(0, tt_best)
        opp_actions = self._select_simultaneous_actions(
            opp_pos, my_pos, obstacles, trails, bomb_owner, bomb_pickup, pb_cell, -my_player, opp_limit, full_matrix
        )
        self._order_actions(my_actions, depth, my_player)
        self._order_actions(opp_actions, depth, -my_player)

        alpha_orig = alpha
        beta_orig = beta
        best_val = -1e18
        best_move = my_actions[0]
        next_turn = turn + 1

        for my_act in my_actions:
            worst_opp = 1e18
            searched_opp = 0
            for opp_act in opp_actions:
                (
                    n_pos_a, n_pos_b, n_trails, n_owner, n_pickup,
                    n_pb_cell, n_pb_owner, n_pb_placed, n_pb_blast, n_winner,
                ) = self._step_raw(
                    pos_a, pos_b, obstacles, trails, bomb_owner, bomb_pickup,
                    pb_cell, pb_owner, pb_placed, pb_blast, turn, my_player, my_act, opp_act,
                )

                if n_winner is not None:
                    v = WIN_SCORE if n_winner == my_player else (-WIN_SCORE if n_winner == -my_player else 0.0)
                elif (
                    n_pb_cell >= 0
                    and n_pb_blast < 0
                    and (n_pb_placed + 2 <= turn <= n_pb_placed + 5)
                    and (BLAST_MASKS[n_pb_cell] & (1 << (n_pos_a if my_player == 1 else n_pos_b)))
                ):
                    v = -250_000.0
                else:
                    child_key = self._zobrist_child(
                        zkey, pos_a, pos_b, trails, bomb_owner, bomb_pickup,
                        pb_cell, pb_owner, pb_placed, pb_blast, turn,
                        n_pos_a, n_pos_b, n_trails, n_owner, n_pickup,
                        n_pb_cell, n_pb_owner, n_pb_placed, n_pb_blast, next_turn,
                    )
                    child_args = (
                        n_pos_a,
                        n_pos_b,
                        obstacles,
                        n_trails,
                        n_owner,
                        n_pickup,
                        n_pb_cell,
                        n_pb_owner,
                        n_pb_placed,
                        n_pb_blast,
                        next_turn,
                        my_player,
                        depth - 1,
                    )
                    if searched_opp and worst_opp < 1e17:
                        scout = self._alphabeta_raw(
                            *child_args, max(alpha, worst_opp - 1e-4), worst_opp, vor_scale, child_key
                        )
                        if scout < worst_opp:
                            v = self._alphabeta_raw(*child_args, alpha, beta, vor_scale, child_key)
                        else:
                            v = worst_opp
                    else:
                        v = self._alphabeta_raw(*child_args, alpha, beta, vor_scale, child_key)

                searched_opp += 1
                if v < worst_opp:
                    worst_opp = v
                if worst_opp <= alpha:
                    self._record_cutoff(depth, -my_player, opp_act)
                    break
            if worst_opp > best_val:
                best_val = worst_opp
                best_move = my_act
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                self._record_cutoff(depth, my_player, my_act)
                break

        flag = _EXACT
        if best_val <= alpha_orig:
            flag = _UPPER
        elif best_val >= beta_orig:
            flag = _LOWER
        self._store_tt(tt_key, depth, flag, best_val, best_move)
        return best_val

    def _fog_survival_2ply(self, pos: int, passable: int) -> tuple[int, int, int]:
        """Fast 2-step self-survival check returning (best_cap_2step, best_deg_2step, good_branches)."""
        m1 = NEIGHBOR_MASKS[pos] & passable
        if not m1:
            return 0, 0, 0
        pass2 = passable & ~(1 << pos)
        best_cap = 0
        best_deg = 0
        good_branches = 0
        while m1:
            lsb = m1 & -m1
            nxt = lsb.bit_length() - 1
            m1 ^= lsb
            d2 = (NEIGHBOR_MASKS[nxt] & pass2).bit_count()
            if d2 > best_deg:
                best_deg = d2
            if d2 >= 3:
                good_branches += 1
            cap2, _, _ = survival_capacity(nxt, pass2)
            if cap2 > best_cap:
                best_cap = cap2
        return best_cap, best_deg, good_branches

    def _eval_fog_move(
        self,
        state: IsolationArenaState,
        my_player: int,
        target: int,
        hypotheses: list[tuple[int, float]],
    ) -> float:
        """Evaluate move `target` under fog-of-war: survival + open-space + gated Voronoi."""
        self._nodes += 1
        my_pos = state.pos_a if my_player == 1 else state.pos_b
        pb_mask = (1 << state.placed_bomb_cell) if state.placed_bomb_cell >= 0 else 0
        new_trails = state.trails | (1 << my_pos)
        passable = ALL_CELLS_MASK & ~(state.obstacles | new_trails | pb_mask)

        deg1_mask = NEIGHBOR_MASKS[target] & passable
        deg1 = deg1_mask.bit_count()
        if deg1 == 0:
            return -WIN_SCORE * 0.95

        # 1. Survival capacity & 2-ply continuation safety (prevents self-trapping)
        cap1, _, raw1 = survival_capacity(target, passable)
        cap2, deg2, good_branches = self._fog_survival_2ply(target, passable)

        # 2. Local open-space density inside target's 5x5 neighborhood
        local_open = (VIEW_MASKS[target] & passable).bit_count()

        # 3. Point-to-point Voronoi heavily gated when opponent belief is uncertain (>8 cells)
        belief_uncertain = state.opp_belief_mask.bit_count() > 8
        vor_score = 0.0
        for opp_hyp, weight in hypotheses:
            my_vor, opp_vor, _, _ = voronoi_territory(
                1 << target, 1 << opp_hyp, passable | (1 << opp_hyp)
            )
            vor_score += weight * (my_vor - opp_vor)
        vor_weight = 1.5 if belief_uncertain else 10.0

        tr, tc = divmod(target, 9)
        on_edge = tr in (0, 8) or tc in (0, 8)
        in_corner = tr in (0, 8) and tc in (0, 8)
        inward_deg = (NEIGHBOR_MASKS[target] & passable & INNER_7X7_MASK).bit_count()

        score = (
            vor_weight * vor_score
            + 5.5 * cap1
            + 4.5 * cap2
            + 5.5 * deg1
            + 3.0 * deg2
            + 1.4 * local_open
            + _CELL_CENTRALITY[target] * (4.2 if belief_uncertain else 2.0)
        )

        # Strong edge/corner discipline when plenty of interior space exists
        if in_corner:
            score -= 28.0 if cap1 > 16 else 18.0
        elif on_edge:
            score -= 18.0 if (inward_deg <= 1 and cap1 > 16) else (14.0 if (deg1 <= 4 and cap1 > 16) else 6.0)

        # Severe penalties for stepping into low-mobility dead ends / narrowing funnels
        if deg1 == 1:
            score -= 45.0
        elif deg1 == 2:
            score -= 14.0
        if deg2 == 0:
            score -= 160.0
        elif deg2 == 1:
            score -= 40.0
        if good_branches == 0 and cap1 > 12:
            score -= 18.0
        if cap1 <= 10:
            score -= (12 - cap1) * 18.0
        if raw1 > 0 and cap2 < raw1 * 0.65:
            score -= (raw1 - cap2) * 8.0

        # Learned bias & blunder aversion from D4-canonicalized ExperienceMemory
        if self.memory._table:
            p_key, p_act = canonical_local_pattern(
                my_pos, state.obstacles, state.trails, state.placed_bomb_cell, None, ("move", target)
            )
            score += self._learned_pattern_bias(p_key, p_act)

        # Exact placed bomb blast & escape verification (both own bomb and opponent bomb)
        if state.placed_bomb_cell >= 0:
            bmask = BLAST_MASKS[state.placed_bomb_cell]
            in_blast = bool(bmask & (1 << target))
            if state.placed_bomb_blast_turn >= 0:
                turns_left = state.placed_bomb_blast_turn - state.turn
                if turns_left <= 0 and in_blast:
                    return -WIN_SCORE * 0.9
                if in_blast and 1 <= turns_left <= 3:
                    opp_h = hypotheses[0][0] if hypotheses else -1
                    if turns_left == 1 and (NEIGHBOR_MASKS[target] & passable & ~bmask) == 0:
                        score -= 2500.0
                    elif not can_escape_own_bomb(target, state.obstacles, new_trails, opp_h, turns_left):
                        score -= 2500.0
            elif (state.turn - state.placed_bomb_placed_turn) >= 1 and in_blast:
                score -= 2500.0

        return score
