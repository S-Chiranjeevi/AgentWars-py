"""Live competition game state and SDK parser for AgentWars 2026.

TODO: Replace placeholder Grid-K rules with the official AgentWars 2026
game rules and SDK payload schema once revealed.
"""

from __future__ import annotations

import random
from typing import Any, Hashable, Optional

from agentwars.core.base import GameState
from agentwars.games.live_eval import evaluate_live_board

# Module-level geometry caches so apply_action/evaluate/order_actions avoid
# recomputing coordinates and bounds checks on every search node.
_CELL_ORDER_CACHE: dict[tuple[int, int], tuple[int, ...]] = {}
_WINDOWS_CACHE: dict[tuple[int, int, int], tuple[tuple[int, ...], ...]] = {}
_WINDOW_MASKS_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}
_ZOBRIST_CACHE: dict[int, tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, int, int]]] = {}


def _get_zobrist_table(
    n_cells: int,
) -> tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, int, int]]:
    cached = _ZOBRIST_CACHE.get(n_cells)
    if cached is not None:
        return cached
    rng = random.Random(0xA6E47_2026 ^ n_cells)
    p1 = tuple(rng.getrandbits(64) for _ in range(n_cells))
    p2 = tuple(rng.getrandbits(64) for _ in range(n_cells))
    side = rng.getrandbits(64)
    passes = (rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
    table = (p1, p2, side, passes)
    _ZOBRIST_CACHE[n_cells] = table
    return table


def _get_cell_order(rows: int, cols: int) -> tuple[int, ...]:
    key = (rows, cols)
    cached = _CELL_ORDER_CACHE.get(key)
    if cached is not None:
        return cached
    cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
    order = tuple(
        sorted(
            range(rows * cols),
            key=lambda idx: abs(idx // cols - cr) + abs(idx % cols - cc),
        )
    )
    _CELL_ORDER_CACHE[key] = order
    return order


def _get_windows(rows: int, cols: int, win_k: int) -> tuple[tuple[int, ...], ...]:
    key = (rows, cols, win_k)
    cached = _WINDOWS_CACHE.get(key)
    if cached is not None:
        return cached
    windows: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + (win_k - 1) * dr, c + (win_k - 1) * dc
                if 0 <= er < rows and 0 <= ec < cols:
                    windows.append(
                        tuple((r + step * dr) * cols + c + step * dc for step in range(win_k))
                    )
    result = tuple(windows)
    _WINDOWS_CACHE[key] = result
    return result


def _get_window_masks(rows: int, cols: int, win_k: int) -> tuple[int, ...]:
    key = (rows, cols, win_k)
    cached = _WINDOW_MASKS_CACHE.get(key)
    if cached is not None:
        return cached
    masks: list[int] = []
    for window in _get_windows(rows, cols, win_k):
        mask = 0
        for idx in window:
            mask |= 1 << idx
        masks.append(mask)
    result = tuple(masks)
    _WINDOW_MASKS_CACHE[key] = result
    return result


def normalize_player(player_id: Any) -> int:
    """Normalize SDK player IDs (e.g., 1, 2, -1, '1', 'P1') to 1 or -1."""
    if player_id in (1, "1", "P1", "p1", "X", "x"):
        return 1
    if player_id in (-1, 2, "-1", "2", "P2", "p2", "O", "o"):
        return -1
    raise ValueError(f"Unsupported player ID: {player_id!r}")


class LiveGameState(GameState):
    """Fast, immutable-board placeholder GameState ready for live rules."""

    __slots__ = (
        "rows",
        "cols",
        "win_k",
        "board",
        "_player",
        "moves_played",
        "last_move",
        "consecutive_passes",
        "_cached_winner",
        "_winner_checked",
        "_cell_order",
        "_windows",
        "_window_masks",
        "_plus_bits",
        "_minus_bits",
        "_zobrist_hash",
    )

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        win_k: int = 3,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
        moves_played: int = 0,
        last_move: Optional[int] = None,
        consecutive_passes: int = 0,
        bitboards: Optional[tuple[int, int]] = None,
        zobrist_hash: Optional[int] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.win_k = win_k
        self.board = board if board is not None else (0,) * (rows * cols)
        self._player = normalize_player(player)
        self.moves_played = moves_played
        self.last_move = last_move
        self.consecutive_passes = consecutive_passes
        self._cached_winner: Optional[int] = None
        self._winner_checked = False
        self._cell_order = _get_cell_order(rows, cols)
        self._windows = _get_windows(rows, cols, win_k)
        self._window_masks = _get_window_masks(rows, cols, win_k)
        if bitboards is None:
            plus_bits = minus_bits = 0
            for idx, cell in enumerate(self.board):
                if cell == 1:
                    plus_bits |= 1 << idx
                elif cell == -1:
                    minus_bits |= 1 << idx
            self._plus_bits = plus_bits
            self._minus_bits = minus_bits
        else:
            self._plus_bits, self._minus_bits = bitboards

        if zobrist_hash is None:
            p1_keys, p2_keys, side_key, pass_keys = _get_zobrist_table(rows * cols)
            h = pass_keys[min(2, self.consecutive_passes)]
            if self._player == -1:
                h ^= side_key
            for idx, cell in enumerate(self.board):
                if cell == 1:
                    h ^= p1_keys[idx]
                elif cell == -1:
                    h ^= p2_keys[idx]
            self._zobrist_hash = h
        else:
            self._zobrist_hash = zobrist_hash

    def zobrist_hash(self) -> int:
        """Return the incrementally maintained 64-bit Zobrist hash."""
        return self._zobrist_hash

    def state_key(self) -> Hashable:
        # The bitboards encode every cell while avoiding a full board-tuple
        # hash at each transposition-table lookup. Keep the 9-field key layout
        # used by memory symmetry handling, but omit last_move: it does not
        # change the position's semantics and would split equivalent positions.
        return (
            self.rows,
            self.cols,
            self.win_k,
            self._plus_bits,
            self._minus_bits,
            self._player,
            self.moves_played,
            None,
            self.consecutive_passes,
        )

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def has_immediate_winning_move(self, player: int) -> bool:
        """Return whether ``player`` can complete a line in one placement."""
        player = normalize_player(player)
        own_bits = self._plus_bits if player == 1 else self._minus_bits
        opp_bits = self._minus_bits if player == 1 else self._plus_bits
        target = self.win_k - 1
        for window_mask in self._window_masks:
            if (window_mask & own_bits).bit_count() == target and not (window_mask & opp_bits):
                return True
        return False

    def order_actions(self, actions: list[Any]) -> list[Any]:
        """Try wins, forced blocks, and forks before positional moves in O(windows * k)."""
        if len(actions) < 2:
            return list(actions)

        # Before either side can have a near-complete line, tactical scanning
        # cannot change the ranking; keep the cheap cached center order.
        if self.moves_played < self.win_k - 1:
            action_set = set(actions)
            ordered = [action for action in self._cell_order if action in action_set]
            if len(ordered) != len(actions):
                for action in actions:
                    if action not in self._cell_order:
                        ordered.append(action)
            return ordered

        k = self.win_k
        me = self._player
        n = len(self.board)
        my_bits = self._plus_bits if me == 1 else self._minus_bits
        opp_bits = self._minus_bits if me == 1 else self._plus_bits
        occupied_bits = my_bits | opp_bits

        wins = [0] * n
        blocks = [0] * n
        forks = [0] * n
        # Bit counts evaluate each line without per-cell Python loops.
        for window_mask in self._window_masks:
            mine = (window_mask & my_bits).bit_count()
            theirs = (window_mask & opp_bits).bit_count()
            empty_count = k - mine - theirs
            if theirs == 0 and empty_count:
                empty_bits = window_mask & ~occupied_bits
                first_bit = empty_bits & -empty_bits
                if mine == k - 1 and empty_count == 1:
                    wins[first_bit.bit_length() - 1] += 1
                elif mine == k - 2 and empty_count == 2:
                    remaining = empty_bits ^ first_bit
                    forks[first_bit.bit_length() - 1] += 1
                    forks[remaining.bit_length() - 1] += 1
            elif mine == 0 and empty_count:
                if theirs == k - 1 and empty_count == 1:
                    empty_bits = window_mask & ~occupied_bits
                    blocks[empty_bits.bit_length() - 1] += 1

        action_set = set(actions)
        winning: list[Any] = []
        blocking: list[Any] = []
        fork_moves: list[Any] = []
        quiet: list[Any] = []
        for action in self._cell_order:
            if action not in action_set:
                continue
            if wins[action]:
                winning.append(action)
            elif blocks[action]:
                blocking.append(action)
            elif forks[action] >= 2:
                fork_moves.append(action)
            else:
                quiet.append(action)
        # Preserve special legal actions such as pass, if a rules variant uses them.
        ordered = winning + blocking + fork_moves + quiet
        if len(ordered) != len(actions):
            for action in actions:
                if action not in self._cell_order:
                    ordered.append(action)
        return ordered

    def apply_action(self, action: int) -> LiveGameState:
        p1_keys, p2_keys, side_key, pass_keys = _get_zobrist_table(self.rows * self.cols)
        cur_pass_key = pass_keys[min(2, self.consecutive_passes)]

        if action == -1:
            next_passes = self.consecutive_passes + 1
            new_hash = (
                self._zobrist_hash
                ^ side_key
                ^ cur_pass_key
                ^ pass_keys[min(2, next_passes)]
            )
            return LiveGameState(
                rows=self.rows,
                cols=self.cols,
                win_k=self.win_k,
                board=self.board,
                player=-self._player,
                moves_played=self.moves_played,
                last_move=None,
                consecutive_passes=next_passes,
                bitboards=(self._plus_bits, self._minus_bits),
                zobrist_hash=new_hash,
            )

        if not (0 <= action < self.rows * self.cols):
            raise ValueError(f"Action {action} out of bounds")
        if self.board[action] != 0:
            raise ValueError(f"Cell {action} is already occupied")

        new_board = list(self.board)
        new_board[action] = self._player
        bit = 1 << action
        plus_bits = self._plus_bits | bit if self._player == 1 else self._plus_bits
        minus_bits = self._minus_bits | bit if self._player == -1 else self._minus_bits
        piece_key = p1_keys[action] if self._player == 1 else p2_keys[action]
        new_hash = (
            self._zobrist_hash
            ^ piece_key
            ^ side_key
            ^ cur_pass_key
            ^ pass_keys[0]
        )
        return LiveGameState(
            rows=self.rows,
            cols=self.cols,
            win_k=self.win_k,
            board=tuple(new_board),
            player=-self._player,
            moves_played=self.moves_played + 1,
            last_move=action,
            consecutive_passes=0,
            bitboards=(plus_bits, minus_bits),
            zobrist_hash=new_hash,
        )

    def _compute_winner(self) -> Optional[int]:
        if self._winner_checked:
            return self._cached_winner
        self._winner_checked = True

        if self.consecutive_passes >= 2:
            self._cached_winner = 0
            return 0

        if self.last_move is not None:
            r, c = divmod(self.last_move, self.cols)
            p = self.board[self.last_move]
            if p != 0 and self._check_from(r, c, p):
                self._cached_winner = p
                return p
        else:
            for idx, p in enumerate(self.board):
                if p != 0:
                    r, c = divmod(idx, self.cols)
                    if self._check_from(r, c, p):
                        self._cached_winner = p
                        return p

        if self.moves_played >= self.rows * self.cols or 0 not in self.board:
            self._cached_winner = 0
            return 0

        self._cached_winner = None
        return None

    def _check_from(self, r: int, c: int, p: int) -> bool:
        rows, cols, k, b = self.rows, self.cols, self.win_k, self.board
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                nr, nc = r + dr * sign, c + dc * sign
                while 0 <= nr < rows and 0 <= nc < cols and b[nr * cols + nc] == p:
                    count += 1
                    if count >= k:
                        return True
                    nr += dr * sign
                    nc += dc * sign
        return False

    def is_terminal(self) -> bool:
        return self._compute_winner() is not None

    def winner(self) -> Optional[int]:
        return self._compute_winner()

    def evaluate(self, player: int) -> float:
        """Fast non-linear positional and tactical score from ``player``'s view."""
        w = self._compute_winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        own_bits = self._plus_bits if player == 1 else self._minus_bits
        opp_bits = self._minus_bits if player == 1 else self._plus_bits
        return evaluate_live_board(
            self.board,
            self.rows,
            self.cols,
            self.win_k,
            player,
            self._windows,
            own_bits=own_bits,
            opp_bits=opp_bits,
            window_masks=self._window_masks,
        )


def parse_raw_state(raw_state: Any) -> LiveGameState:
    """Parse an SDK dict/object into a LiveGameState."""
    get = raw_state.get if isinstance(raw_state, dict) else lambda k, d=None: getattr(raw_state, k, d)

    raw_board = get("board")
    if raw_board is None:
        raise ValueError("raw_state missing 'board'")

    if raw_board and isinstance(raw_board[0], (list, tuple)):
        rows = len(raw_board)
        cols = len(raw_board[0])
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for row in raw_board for cell in row]
    else:
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for cell in raw_board]
        rows = get("rows", 3)
        cols = get("cols", 3)

    player = normalize_player(get("player", get("current_player", 1)))
    win_k = get("win_k", min(rows, cols))
    moves_played = get("moves_played", sum(1 for c in flat_board if c != 0))
    last_move = get("last_move", None)
    consecutive_passes = get("consecutive_passes", 0)

    return LiveGameState(
        rows=rows,
        cols=cols,
        win_k=win_k,
        board=tuple(flat_board),
        player=player,
        moves_played=moves_played,
        last_move=last_move,
        consecutive_passes=consecutive_passes,
    )
