"""Isolation Arena (AgentWars 2026) exact game engine, fog-of-war, and GameState adapter.

Implements all rules from the official AgentWars 2026 Isolation Arena specification:
- 9x9 grid (81 squares), symmetric starting positions, 2 to 6 fixed obstacles
- Simultaneous 8-directional movement, trails on vacated squares, collision blocking
- 5x5 partial visibility (fog of war) with global obstacle & bomb visibility
- Bomb pickup on centre (4,4) appearing on a random turn in [3, 12]
- Bomb placement with secret countdown in {2, 3, 4, 5}, 3x3 blast clearing trails
- Exact turn order: Start -> Choose -> Move -> Place -> Blast
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Optional

from agentwars.core.base import GameState

ROWS = 9
COLS = 9
N_CELLS = ROWS * COLS
CENTER_R = 4
CENTER_C = 4
CENTER_CELL = CENTER_R * COLS + CENTER_C
ALL_CELLS_MASK = (1 << N_CELLS) - 1

# 8-directional offsets: (dr, dc)
DIRS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),   # N
    (-1, 1),   # NE
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
)

DIR_NAMES: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
DIR_NAME_TO_DELTA: dict[str, tuple[int, int]] = dict(zip(DIR_NAMES, DIRS_8))
DELTA_TO_DIR_NAME: dict[tuple[int, int], str] = dict(zip(DIRS_8, DIR_NAMES))

BOMB_COUNTDOWNS: tuple[int, ...] = (2, 3, 4, 5)


def cell_rc(cell: int) -> tuple[int, int]:
    return divmod(cell, COLS)


def rc_cell(r: int, c: int) -> int:
    return r * COLS + c


def _build_masks() -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
]:
    neighbors: list[int] = []
    blasts: list[int] = []
    views: list[int] = []
    neighbor_lists: list[tuple[int, ...]] = []

    for idx in range(N_CELLS):
        r, c = divmod(idx, COLS)
        n_mask = 0
        n_list: list[int] = []
        for dr, dc in DIRS_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                n_idx = nr * COLS + nc
                n_mask |= 1 << n_idx
                n_list.append(n_idx)
        neighbors.append(n_mask)
        blasts.append(n_mask | (1 << idx))
        neighbor_lists.append(tuple(n_list))

        v_mask = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    v_mask |= 1 << (nr * COLS + nc)
        views.append(v_mask)

    return tuple(neighbors), tuple(blasts), tuple(views), tuple(neighbor_lists)


NEIGHBOR_MASKS, BLAST_MASKS, VIEW_MASKS, NEIGHBOR_LISTS = _build_masks()

# Bitboard shift masks for O(1) parallel 8-neighbor expansion
NOT_COL_0 = 0
NOT_COL_8 = 0
for _r in range(ROWS):
    for _c in range(COLS):
        _bit = 1 << (_r * COLS + _c)
        if _c != 0:
            NOT_COL_0 |= _bit
        if _c != COLS - 1:
            NOT_COL_8 |= _bit


# Precomputed 81x81 O(1) Chebyshev & Manhattan distance lookup tables
_CHEB_TABLE: tuple[int, ...] = tuple(
    max(abs(a // COLS - b // COLS), abs(a % COLS - b % COLS))
    for a in range(N_CELLS)
    for b in range(N_CELLS)
)
_MANH_TABLE: tuple[int, ...] = tuple(
    abs(a // COLS - b // COLS) + abs(a % COLS - b % COLS)
    for a in range(N_CELLS)
    for b in range(N_CELLS)
)


def bitboard_dilate(mask: int) -> int:
    """Expand a 9x9 bitboard by 1 step in all 8 directions in O(1) bit ops."""
    if not mask:
        return 0
    horiz = mask | ((mask & NOT_COL_0) >> 1) | ((mask & NOT_COL_8) << 1)
    return (horiz | (horiz >> COLS) | ((horiz << COLS) & ALL_CELLS_MASK)) & ALL_CELLS_MASK


def chebyshev_dist(a: int, b: int) -> int:
    if 0 <= a < N_CELLS and 0 <= b < N_CELLS:
        return _CHEB_TABLE[a * N_CELLS + b]
    ar, ac = divmod(a, COLS)
    br, bc = divmod(b, COLS)
    return max(abs(ar - br), abs(ac - bc))


def manhattan_dist(a: int, b: int) -> int:
    if 0 <= a < N_CELLS and 0 <= b < N_CELLS:
        return _MANH_TABLE[a * N_CELLS + b]
    ar, ac = divmod(a, COLS)
    br, bc = divmod(b, COLS)
    return abs(ar - br) + abs(ac - bc)


# Action type: ("move", target_cell) or ("bomb", countdown)
Action = tuple[str, int]


def make_move_action(target_cell: int) -> Action:
    return ("move", target_cell)


def make_bomb_action(countdown: int) -> Action:
    return ("bomb", countdown)


def _coerce_int(value: Any, *, allow_string: bool = True) -> Optional[int]:
    """Convert an integral scalar while rejecting booleans, NaN, and malformed strings."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if allow_string and isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if digits and digits.isdigit() and len(digits) <= 12:
            try:
                return int(text)
            except ValueError:
                return None
    return None


def _coerce_bool(value: Any, default: bool = False) -> bool:
    """Parse JSON-style booleans without treating the text 'false' as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"true", "1", "yes", "on"}:
            return True
        if value in {"false", "0", "no", "off", ""}:
            return False
    return default


def decode_isolation_action(raw: Any, my_pos: int) -> Action:
    """Decode any SDK action format into canonical ('move', cell) or ('bomb', countdown)."""
    if isinstance(my_pos, bool) or not isinstance(my_pos, int) or not 0 <= my_pos < N_CELLS:
        raise ValueError("Invalid current Isolation position")
    if isinstance(raw, tuple) and len(raw) == 2:
        kind, val = raw
        if kind == "move" and isinstance(val, int) and not isinstance(val, bool) and 0 <= val < N_CELLS:
            return ("move", val)
        if kind == "bomb" and isinstance(val, int) and not isinstance(val, bool) and val in BOMB_COUNTDOWNS:
            return ("bomb", val)
        if (
            isinstance(kind, int)
            and not isinstance(kind, bool)
            and isinstance(val, int)
            and not isinstance(val, bool)
            and 0 <= kind < ROWS
            and 0 <= val < COLS
        ):
            return ("move", kind * COLS + val)

    if isinstance(raw, int) and not isinstance(raw, bool):
        if 0 <= raw < N_CELLS:
            return ("move", raw)

    if isinstance(raw, dict):
        act_type = str(raw.get("type", raw.get("action", ""))).lower()
        if "bomb" in act_type or "countdown" in raw:
            cd = _coerce_int(raw.get("countdown", raw.get("turns", 3)))
            if cd in BOMB_COUNTDOWNS:
                return ("bomb", cd)
            raise ValueError("Invalid Isolation bomb countdown")
        if "to" in raw and isinstance(raw["to"], (list, tuple)) and len(raw["to"]) == 2:
            r, c = _coerce_int(raw["to"][0]), _coerce_int(raw["to"][1])
            if r is not None and c is not None and 0 <= r < ROWS and 0 <= c < COLS:
                return ("move", r * COLS + c)
        r = raw.get("row", raw.get("r", raw.get("y")))
        c = raw.get("col", raw.get("c", raw.get("x")))
        r, c = _coerce_int(r), _coerce_int(c)
        if r is not None and c is not None and 0 <= r < ROWS and 0 <= c < COLS:
            return ("move", r * COLS + c)
        d = raw.get("dir", raw.get("direction"))
        if isinstance(d, str):
            raw = d

    if isinstance(raw, str):
        s = raw.strip()
        su = s.upper()
        if su in DIR_NAME_TO_DELTA:
            dr, dc = DIR_NAME_TO_DELTA[su]
            mr, mc = divmod(my_pos, COLS)
            nr, nc = mr + dr, mc + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                return ("move", nr * COLS + nc)
        if su.startswith("BOMB"):
            parts = su.replace(":", " ").replace("_", " ").split()
            cd = _coerce_int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 3
            if cd in BOMB_COUNTDOWNS:
                return ("bomb", cd)
        for sep in (",", " "):
            if sep in s:
                parts = [p.strip() for p in s.split(sep) if p.strip()]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    r, c = _coerce_int(parts[0]), _coerce_int(parts[1])
                    if r is not None and c is not None and 0 <= r < ROWS and 0 <= c < COLS:
                        return ("move", r * COLS + c)
        if s.isdigit():
            val = _coerce_int(s)
            if val is not None and 0 <= val < N_CELLS:
                return ("move", val)

    raise ValueError(f"Cannot decode Isolation Arena action: {raw!r}")


@dataclass
class IsolationObservation:
    """Partial-observability observation visible to one agent at the start of a turn."""

    turn: int
    my_player: int  # 1 or -1
    my_pos: int
    opp_pos: Optional[int]  # None if outside 5x5 view (except turn 1 when known)
    obstacles: int  # 81-bit mask (globally known)
    visible_mask: int  # 81-bit mask of 5x5 view around my_pos
    visible_trails: int  # 81-bit mask of trails currently inside 5x5 view
    bomb_pickup_pos: Optional[int]  # CENTER_CELL if active, else None
    bomb_owner: int  # 0 = none, 1 = A, -1 = B (note: only owner knows if they hold, or if public)
    i_have_bomb: bool
    placed_bomb_cell: Optional[int]
    placed_bomb_placed_turn: Optional[int]
    my_bomb_countdown: Optional[int]  # Only known if I placed it
    opp_start_pos: int
    winner: Optional[int] = None


@dataclass
class IsolationFullState:
    """Exact ground-truth state for the Isolation Arena simulator."""

    turn: int = 1
    pos_a: int = rc_cell(4, 3)
    pos_b: int = rc_cell(4, 5)
    start_a: int = rc_cell(4, 3)
    start_b: int = rc_cell(4, 5)
    obstacles: int = 0
    trails: int = 0
    bomb_spawn_turn: int = 6
    bomb_pickup_active: bool = False
    bomb_destroyed: bool = False
    bomb_owner: int = 0  # 0 = none, 1 = A, -1 = B
    placed_bomb_cell: int = -1
    placed_bomb_owner: int = 0
    placed_bomb_placed_turn: int = -1
    placed_bomb_blast_turn: int = -1
    winner: Optional[int] = None

    @classmethod
    def new_random(
        cls,
        seed: Optional[int] = None,
        num_obstacle_pairs: Optional[int] = None,
    ) -> "IsolationFullState":
        """Create a symmetric 9x9 starting board with 2-6 obstacles and bomb turn 3-12."""
        rng = random.Random(seed)
        if num_obstacle_pairs is None:
            num_obstacle_pairs = rng.randint(1, 3)  # 2, 4, or 6 obstacles symmetrically

        # Symmetric starting positions near centre, two squares apart (like Figure 1)
        pos_a = rc_cell(4, 3)
        pos_b = rc_cell(4, 5)
        forbidden = {pos_a, pos_b, CENTER_CELL}

        obs_mask = 0
        placed_pairs = 0
        attempts = 0
        while placed_pairs < num_obstacle_pairs and attempts < 100:
            attempts += 1
            r = rng.randint(0, ROWS - 1)
            c = rng.randint(0, 3)  # left half
            c1 = rc_cell(r, c)
            c2 = rc_cell(r, COLS - 1 - c)
            if c1 in forbidden or c2 in forbidden:
                continue
            if (obs_mask & (1 << c1)) or (obs_mask & (1 << c2)):
                continue
            obs_mask |= (1 << c1) | (1 << c2)
            placed_pairs += 1

        state = cls(
            turn=1,
            pos_a=pos_a,
            pos_b=pos_b,
            start_a=pos_a,
            start_b=pos_b,
            obstacles=obs_mask,
            trails=0,
            bomb_spawn_turn=rng.randint(3, 12),
        )
        state.begin_turn()
        return state

    def clone(self) -> "IsolationFullState":
        return IsolationFullState(
            turn=self.turn,
            pos_a=self.pos_a,
            pos_b=self.pos_b,
            start_a=self.start_a,
            start_b=self.start_b,
            obstacles=self.obstacles,
            trails=self.trails,
            bomb_spawn_turn=self.bomb_spawn_turn,
            bomb_pickup_active=self.bomb_pickup_active,
            bomb_destroyed=self.bomb_destroyed,
            bomb_owner=self.bomb_owner,
            placed_bomb_cell=self.placed_bomb_cell,
            placed_bomb_owner=self.placed_bomb_owner,
            placed_bomb_placed_turn=self.placed_bomb_placed_turn,
            placed_bomb_blast_turn=self.placed_bomb_blast_turn,
            winner=self.winner,
        )

    def _placed_bomb_mask(self) -> int:
        return (1 << self.placed_bomb_cell) if self.placed_bomb_cell >= 0 else 0

    def normal_move_mask(self, player: int) -> int:
        pos = self.pos_a if player == 1 else self.pos_b
        opp_pos = self.pos_b if player == 1 else self.pos_a
        blocked = self.obstacles | self.trails | (1 << opp_pos) | self._placed_bomb_mask()
        return NEIGHBOR_MASKS[pos] & ~blocked

    def legal_actions(self, player: int) -> list[Action]:
        if self.winner is not None:
            return []
        mask = self.normal_move_mask(player)
        actions: list[Action] = []
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            actions.append(("move", idx))
            m ^= lsb
        if self.bomb_owner == player and self.placed_bomb_cell < 0:
            for cd in BOMB_COUNTDOWNS:
                actions.append(("bomb", cd))
        return actions

    def begin_turn(self) -> None:
        """Step 1 (Start): Bomb spawn check & normal-move survival check."""
        if self.winner is not None:
            return

        # Bomb appearance check (Turns 3..12)
        if (
            self.bomb_spawn_turn > 0
            and not self.bomb_pickup_active
            and not self.bomb_destroyed
            and self.bomb_owner == 0
            and self.placed_bomb_cell < 0
            and self.turn >= self.bomb_spawn_turn
        ):
            if self.turn <= 12:
                if self.pos_a != CENTER_CELL and self.pos_b != CENTER_CELL:
                    self.trails &= ~(1 << CENTER_CELL)
                    self.bomb_pickup_active = True
                elif self.turn == 12:
                    # Stayed occupied through Turn 12 -> no bomb appears
                    self.bomb_spawn_turn = -1
            else:
                self.bomb_spawn_turn = -1

        can_a = self.normal_move_mask(1) != 0
        can_b = self.normal_move_mask(-1) != 0
        if not can_a and not can_b:
            self.winner = 0
        elif not can_a:
            self.winner = -1
        elif not can_b:
            self.winner = 1

    def step(self, action_a: Action, action_b: Action) -> None:
        """Execute Steps 2-5 of a turn simultaneously, then advance to next turn's Start."""
        if self.winner is not None:
            return

        legal_a = self.legal_actions(1)
        legal_b = self.legal_actions(-1)
        a_valid = action_a in legal_a
        b_valid = action_b in legal_b
        if not a_valid and not b_valid:
            self.winner = 0
            return
        if not a_valid:
            self.winner = -1
            return
        if not b_valid:
            self.winner = 1
            return

        kind_a, val_a = action_a
        kind_b, val_b = action_b

        # Step 3: Move
        if kind_a == "move" and kind_b == "move" and val_a == val_b:
            # Both chose the same empty square -> neither moves, square becomes trail
            self.trails |= 1 << val_a
            if self.bomb_pickup_active and val_a == CENTER_CELL:
                self.bomb_pickup_active = False
                self.bomb_destroyed = True
        else:
            if kind_a == "move":
                self.trails |= 1 << self.pos_a
                self.pos_a = val_a
                if self.bomb_pickup_active and self.pos_a == CENTER_CELL:
                    self.bomb_pickup_active = False
                    self.bomb_owner = 1
            if kind_b == "move":
                self.trails |= 1 << self.pos_b
                self.pos_b = val_b
                if self.bomb_pickup_active and self.pos_b == CENTER_CELL:
                    self.bomb_pickup_active = False
                    self.bomb_owner = -1

        # Step 4: Place
        if kind_a == "bomb":
            self.bomb_owner = 0
            self.placed_bomb_cell = self.pos_a
            self.placed_bomb_owner = 1
            self.placed_bomb_placed_turn = self.turn
            self.placed_bomb_blast_turn = self.turn + val_a
        if kind_b == "bomb":
            self.bomb_owner = 0
            self.placed_bomb_cell = self.pos_b
            self.placed_bomb_owner = -1
            self.placed_bomb_placed_turn = self.turn
            self.placed_bomb_blast_turn = self.turn + val_b

        # Step 5: Blast
        if self.placed_bomb_cell >= 0 and self.turn == self.placed_bomb_blast_turn:
            blast_mask = BLAST_MASKS[self.placed_bomb_cell]
            self.trails &= ~blast_mask
            a_hit = bool(blast_mask & (1 << self.pos_a))
            b_hit = bool(blast_mask & (1 << self.pos_b))
            self.placed_bomb_cell = -1
            self.placed_bomb_owner = 0
            self.placed_bomb_placed_turn = -1
            self.placed_bomb_blast_turn = -1
            if a_hit and b_hit:
                self.winner = 0
                return
            if a_hit:
                self.winner = -1
                return
            if b_hit:
                self.winner = 1
                return

        self.turn += 1
        self.begin_turn()

    def to_observation(self, player: int) -> IsolationObservation:
        """Build the 5x5 partial-observability observation for `player`."""
        my_pos = self.pos_a if player == 1 else self.pos_b
        opp_pos = self.pos_b if player == 1 else self.pos_a
        opp_start = self.start_b if player == 1 else self.start_a
        v_mask = VIEW_MASKS[my_pos]
        visible_opp = opp_pos if (self.turn == 1 or (v_mask & (1 << opp_pos))) else None
        my_cd = (
            (self.placed_bomb_blast_turn - self.placed_bomb_placed_turn)
            if (self.placed_bomb_cell >= 0 and self.placed_bomb_owner == player)
            else None
        )
        return IsolationObservation(
            turn=self.turn,
            my_player=player,
            my_pos=my_pos,
            opp_pos=visible_opp,
            obstacles=self.obstacles,
            visible_mask=v_mask,
            visible_trails=self.trails & v_mask,
            bomb_pickup_pos=CENTER_CELL if self.bomb_pickup_active else None,
            bomb_owner=self.bomb_owner,
            i_have_bomb=(self.bomb_owner == player),
            placed_bomb_cell=self.placed_bomb_cell if self.placed_bomb_cell >= 0 else None,
            placed_bomb_placed_turn=(
                self.placed_bomb_placed_turn if self.placed_bomb_cell >= 0 else None
            ),
            my_bomb_countdown=my_cd,
            opp_start_pos=opp_start,
            winner=self.winner,
        )


class IsolationArenaState(GameState):
    """Sequential-approximation GameState wrapper for Isolation Arena.

    Used by HybridPortfolioAgent / AlphaBetaAgent / MCTSAgent when needed, and
    directly carries the full or believed state for IsolationMasterAgent.
    """

    __slots__ = (
        "turn",
        "pos_a",
        "pos_b",
        "obstacles",
        "trails",
        "bomb_owner",
        "bomb_pickup_active",
        "placed_bomb_cell",
        "placed_bomb_owner",
        "placed_bomb_placed_turn",
        "placed_bomb_blast_turn",
        "_player",
        "_winner",
        "opp_belief_mask",
        "known_clear_mask",
        "my_player",
        "last_move",
    )

    def __init__(
        self,
        turn: int = 1,
        pos_a: int = rc_cell(4, 3),
        pos_b: int = rc_cell(4, 5),
        obstacles: int = 0,
        trails: int = 0,
        bomb_owner: int = 0,
        bomb_pickup_active: bool = False,
        placed_bomb_cell: int = -1,
        placed_bomb_owner: int = 0,
        placed_bomb_placed_turn: int = -1,
        placed_bomb_blast_turn: int = -1,
        player: int = 1,
        winner: Optional[int] = None,
        opp_belief_mask: int = 0,
        known_clear_mask: int = 0,
        my_player: int = 1,
        last_move: Optional[Action] = None,
    ) -> None:
        self.turn = turn
        self.pos_a = pos_a
        self.pos_b = pos_b
        self.obstacles = obstacles
        self.trails = trails
        self.bomb_owner = bomb_owner
        self.bomb_pickup_active = bomb_pickup_active
        self.placed_bomb_cell = placed_bomb_cell
        self.placed_bomb_owner = placed_bomb_owner
        self.placed_bomb_placed_turn = placed_bomb_placed_turn
        self.placed_bomb_blast_turn = placed_bomb_blast_turn
        self._player = player
        self._winner = winner
        self.opp_belief_mask = opp_belief_mask or (1 << pos_b)
        self.known_clear_mask = known_clear_mask
        self.my_player = my_player
        self.last_move = last_move

    def state_key(self) -> Hashable:
        return (
            self.turn,
            self.pos_a,
            self.pos_b,
            self.obstacles,
            self.trails,
            self.bomb_owner,
            self.bomb_pickup_active,
            self.placed_bomb_cell,
            self.placed_bomb_blast_turn,
            self._player,
        )

    def current_player(self) -> int:
        return self._player

    def _blocked_for(self, player: int) -> int:
        opp_pos = self.pos_b if player == 1 else self.pos_a
        pb = (1 << self.placed_bomb_cell) if self.placed_bomb_cell >= 0 else 0
        return self.obstacles | self.trails | (1 << opp_pos) | pb

    def legal_actions(self) -> list[Action]:
        if self._winner is not None:
            return []
        pos = self.pos_a if self._player == 1 else self.pos_b
        mask = NEIGHBOR_MASKS[pos] & ~self._blocked_for(self._player)
        actions: list[Action] = []
        m = mask
        while m:
            lsb = m & -m
            actions.append(("move", lsb.bit_length() - 1))
            m ^= lsb
        if self.bomb_owner == self._player and self.placed_bomb_cell < 0:
            for cd in BOMB_COUNTDOWNS:
                actions.append(("bomb", cd))
        return actions

    def apply_action(self, action: Action) -> "IsolationArenaState":
        kind, val = action
        pos_a, pos_b = self.pos_a, self.pos_b
        trails = self.trails
        bomb_owner = self.bomb_owner
        bomb_pickup = self.bomb_pickup_active
        pb_cell = self.placed_bomb_cell
        pb_owner = self.placed_bomb_owner
        pb_placed = self.placed_bomb_placed_turn
        pb_blast = self.placed_bomb_blast_turn
        turn = self.turn
        winner = self._winner

        if self._player == 1:
            if kind == "move":
                trails |= 1 << pos_a
                pos_a = val
                if bomb_pickup and pos_a == CENTER_CELL:
                    bomb_pickup = False
                    bomb_owner = 1
            elif kind == "bomb":
                bomb_owner = 0
                pb_cell = pos_a
                pb_owner = 1
                pb_placed = turn
                pb_blast = turn + val
            next_player = -1
        else:
            if kind == "move":
                trails |= 1 << pos_b
                pos_b = val
                if bomb_pickup and pos_b == CENTER_CELL:
                    bomb_pickup = False
                    bomb_owner = -1
            elif kind == "bomb":
                bomb_owner = 0
                pb_cell = pos_b
                pb_owner = -1
                pb_placed = turn
                pb_blast = turn + val

            # Resolve end-of-turn blast after both players moved
            if pb_cell >= 0 and pb_blast >= 0 and turn >= pb_blast:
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
            turn += 1
            next_player = 1

        nxt = IsolationArenaState(
            turn=turn,
            pos_a=pos_a,
            pos_b=pos_b,
            obstacles=self.obstacles,
            trails=trails,
            bomb_owner=bomb_owner,
            bomb_pickup_active=bomb_pickup,
            placed_bomb_cell=pb_cell,
            placed_bomb_owner=pb_owner,
            placed_bomb_placed_turn=pb_placed,
            placed_bomb_blast_turn=pb_blast,
            player=next_player,
            winner=winner,
            opp_belief_mask=self.opp_belief_mask,
            known_clear_mask=self.known_clear_mask,
            my_player=self.my_player,
            last_move=action,
        )
        if nxt._winner is None and next_player == 1:
            can_a = (NEIGHBOR_MASKS[pos_a] & ~nxt._blocked_for(1)) != 0
            can_b = (NEIGHBOR_MASKS[pos_b] & ~nxt._blocked_for(-1)) != 0
            if not can_a and not can_b:
                nxt._winner = 0
            elif not can_a:
                nxt._winner = -1
            elif not can_b:
                nxt._winner = 1
        elif nxt._winner is None:
            can_next = (NEIGHBOR_MASKS[pos_b] & ~nxt._blocked_for(-1)) != 0
            if not can_next:
                nxt._winner = 1
        return nxt

    def is_terminal(self) -> bool:
        return self._winner is not None

    def winner(self) -> Optional[int]:
        return self._winner

    def evaluate(self, player: int) -> float:
        from agentwars.games.isolation_eval import evaluate_isolation_state

        return evaluate_isolation_state(self, player)

    def order_actions(self, actions: list[Action]) -> list[Action]:
        pos = self.pos_a if self._player == 1 else self.pos_b
        opp_pos = self.pos_b if self._player == 1 else self.pos_a
        blocked = self._blocked_for(self._player)

        def _score(act: Action) -> tuple[int, int]:
            kind, val = act
            if kind == "bomb":
                return (0, -val)
            # Prefer moves with high 2nd-step mobility and closeness to center/bomb
            deg = (NEIGHBOR_MASKS[val] & ~(blocked | (1 << pos))).bit_count()
            center_bonus = 8 - chebyshev_dist(val, CENTER_CELL)
            pickup_bonus = 20 if (self.bomb_pickup_active and val == CENTER_CELL) else 0
            opp_dist = -chebyshev_dist(val, opp_pos)
            return (1, pickup_bonus + deg * 4 + center_bonus + opp_dist)

        return sorted(actions, key=_score, reverse=True)


def parse_isolation_raw_state(raw_state: Any) -> IsolationArenaState:
    """Parse flexible SDK JSON/dict payloads for Isolation Arena into IsolationArenaState."""
    if isinstance(raw_state, IsolationArenaState):
        return raw_state
    if isinstance(raw_state, IsolationObservation):
        pos_a = raw_state.my_pos if raw_state.my_player == 1 else (raw_state.opp_pos or raw_state.opp_start_pos)
        pos_b = raw_state.my_pos if raw_state.my_player == -1 else (raw_state.opp_pos or raw_state.opp_start_pos)
        return IsolationArenaState(
            turn=raw_state.turn,
            pos_a=pos_a,
            pos_b=pos_b,
            obstacles=raw_state.obstacles,
            trails=raw_state.visible_trails,
            bomb_owner=raw_state.bomb_owner,
            bomb_pickup_active=raw_state.bomb_pickup_pos is not None,
            placed_bomb_cell=raw_state.placed_bomb_cell if raw_state.placed_bomb_cell is not None else -1,
            placed_bomb_placed_turn=(
                raw_state.placed_bomb_placed_turn
                if raw_state.placed_bomb_placed_turn is not None
                else -1
            ),
            placed_bomb_blast_turn=(
                (raw_state.placed_bomb_placed_turn + raw_state.my_bomb_countdown)
                if (raw_state.placed_bomb_placed_turn is not None and raw_state.my_bomb_countdown is not None)
                else -1
            ),
            player=raw_state.my_player,
            winner=raw_state.winner,
            my_player=raw_state.my_player,
        )

    if not isinstance(raw_state, dict):
        raise ValueError(f"Unsupported raw_state type: {type(raw_state)!r}")

    def _to_cell(v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, int) and not isinstance(v, bool):
            return v if 0 <= v < N_CELLS else None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            r, c = _coerce_int(v[0]), _coerce_int(v[1])
            if r is not None and c is not None and 0 <= r < ROWS and 0 <= c < COLS:
                return r * COLS + c
            return None
        if isinstance(v, dict):
            r = v.get("row", v.get("r", v.get("y")))
            c = v.get("col", v.get("c", v.get("x")))
            if r is not None and c is not None:
                r, c = _coerce_int(r), _coerce_int(c)
                if r is not None and c is not None and 0 <= r < ROWS and 0 <= c < COLS:
                    return r * COLS + c
        return None

    def _to_mask(items: Any) -> int:
        if isinstance(items, bool):
            raise ValueError("Isolation bitboard mask cannot be boolean")
        if isinstance(items, int) and not isinstance(items, bool):
            if items < 0:
                raise ValueError("Isolation bitboard masks must be non-negative")
            return items & ALL_CELLS_MASK
        mask = 0
        if isinstance(items, Iterable) and not isinstance(items, (str, bytes, dict)):
            for index, item in enumerate(items):
                if index >= N_CELLS:
                    break
                c = _to_cell(item)
                if c is not None:
                    mask |= 1 << c
        return mask

    turn = _coerce_int(raw_state.get("turn", raw_state.get("t", raw_state.get("round", 1))))
    if turn is None or turn < 1:
        raise ValueError("Isolation turn must be a positive integer")
    my_player_raw = raw_state.get("my_player", raw_state.get("player", raw_state.get("you", 1)))
    if isinstance(my_player_raw, bool):
        raise ValueError("Isolation player id must be 1 or -1")
    my_player = 1 if my_player_raw in (1, "1", "A", "a", "P1", "p1") else -1

    my_pos = _to_cell(
        raw_state.get("my_pos", raw_state.get("pos", raw_state.get("self_pos", raw_state.get("position"))))
    )
    opp_pos = _to_cell(
        raw_state.get("opp_pos", raw_state.get("opp", raw_state.get("opponent_pos")))
    )
    opp_start = _to_cell(raw_state.get("opp_start_pos", raw_state.get("oppStart")))

    obstacles = _to_mask(raw_state.get("obstacles", raw_state.get("fixed_obstacles", [])))
    trails = _to_mask(raw_state.get("trails", raw_state.get("blocked", [])))

    # Optional 2D grid parsing if obstacles/trails are encoded in a 9x9 matrix
    grid = raw_state.get("board", raw_state.get("grid", raw_state.get("view")))
    if isinstance(grid, list) and len(grid) == ROWS and isinstance(grid[0], list):
        for r in range(ROWS):
            for c in range(COLS):
                val = grid[r][c]
                idx = r * COLS + c
                if val in ("#", "X", "obstacle", 2, -2):
                    obstacles |= 1 << idx
                elif val in ("T", "trail", "*", 3):
                    trails |= 1 << idx
                elif val in ("A", "self", 1) and my_pos is None:
                    my_pos = idx
                elif val in ("B", "opp", -1) and opp_pos is None:
                    opp_pos = idx

    if my_pos is None:
        pos_fields = ("my_pos", "pos", "self_pos", "position")
        if any(key in raw_state and raw_state[key] is not None for key in pos_fields):
            raise ValueError("Isolation state has an invalid player position")
        my_pos = rc_cell(4, 3) if my_player == 1 else rc_cell(4, 5)
    if opp_pos is None:
        opp_pos = opp_start if opp_start is not None else (rc_cell(4, 5) if my_player == 1 else rc_cell(4, 3))

    pos_a = my_pos if my_player == 1 else opp_pos
    pos_b = my_pos if my_player == -1 else opp_pos

    placed_obj = raw_state.get("placed")
    bomb_info = raw_state.get("bomb", {})
    if isinstance(placed_obj, dict):
        pickup_active = _coerce_bool(raw_state.get("pickup", raw_state.get("bomb_pickup_active", False)))
        bomb_owner_raw = raw_state.get("bomb_owner", 0)
        pb_cell = _to_cell(placed_obj.get("pos", placed_obj.get("placed_at")))
        pb_turn = placed_obj.get("pt", placed_obj.get("placed_turn", -1))
        pb_cd = placed_obj.get("cd", placed_obj.get("countdown"))
    elif isinstance(bomb_info, dict) and bomb_info:
        pickup_active = _coerce_bool(
            bomb_info.get("pickup_active", bomb_info.get("on_board", raw_state.get("pickup", False)))
        )
        bomb_owner_raw = bomb_info.get("owner", raw_state.get("bomb_owner", 0))
        pb_cell = _to_cell(bomb_info.get("placed_at", bomb_info.get("placed_cell")))
        pb_turn = bomb_info.get("placed_turn", -1)
        pb_cd = bomb_info.get("countdown")
    else:
        pickup_active = _coerce_bool(raw_state.get("pickup", raw_state.get("bomb_pickup_active", False)))
        bomb_owner_raw = raw_state.get("bomb_owner", 0)
        pb_cell = _to_cell(raw_state.get("placed_bomb_cell"))
        pb_turn = raw_state.get("placed_bomb_placed_turn", -1)
        pb_cd = raw_state.get("my_bomb_countdown")

    if any(_coerce_bool(raw_state.get(key)) for key in ("i_have_bomb", "has_bomb", "hasBomb")):
        bomb_owner = my_player
    elif isinstance(bomb_owner_raw, bool):
        bomb_owner = 0
    elif bomb_owner_raw in (1, "A", "P1"):
        bomb_owner = 1
    elif bomb_owner_raw in (-1, 2, "B", "P2"):
        bomb_owner = -1
    else:
        bomb_owner = 0

    pb_cell_int = pb_cell if pb_cell is not None else -1
    pb_turn_value = _coerce_int(pb_turn)
    pb_turn_int = pb_turn_value if pb_turn_value is not None and pb_turn_value >= 0 else -1
    countdown = _coerce_int(pb_cd)
    pb_blast_int = (
        pb_turn_int + countdown
        if pb_cell_int >= 0 and pb_turn_int >= 0 and countdown is not None and 0 <= countdown <= 5
        else -1
    )

    return IsolationArenaState(
        turn=turn,
        pos_a=pos_a,
        pos_b=pos_b,
        obstacles=obstacles,
        trails=trails,
        bomb_owner=bomb_owner,
        bomb_pickup_active=pickup_active,
        placed_bomb_cell=pb_cell_int,
        placed_bomb_placed_turn=pb_turn_int,
        placed_bomb_blast_turn=pb_blast_int,
        player=my_player,
        my_player=my_player,
    )
