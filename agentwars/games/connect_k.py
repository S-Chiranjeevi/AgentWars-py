"""Generalized Connect-K game (covers Connect-4, Connect-7, etc.)."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState

_CONNECT_ORDER_CACHE: dict[int, tuple[int, ...]] = {}
_CONNECT_WINDOWS_CACHE: dict[tuple[int, int, int], tuple[tuple[int, ...], ...]] = {}


def _get_col_order(cols: int) -> tuple[int, ...]:
    cached = _CONNECT_ORDER_CACHE.get(cols)
    if cached is not None:
        return cached
    center = cols // 2
    order = tuple(sorted(range(cols), key=lambda c: abs(c - center)))
    _CONNECT_ORDER_CACHE[cols] = order
    return order


def _get_connect_windows(rows: int, cols: int, win_k: int) -> tuple[tuple[int, ...], ...]:
    key = (rows, cols, win_k)
    cached = _CONNECT_WINDOWS_CACHE.get(key)
    if cached is not None:
        return cached
    windows: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er = r + (win_k - 1) * dr
                ec = c + (win_k - 1) * dc
                if 0 <= er < rows and 0 <= ec < cols:
                    windows.append(
                        tuple((r + step * dr) * cols + c + step * dc for step in range(win_k))
                    )
    res = tuple(windows)
    _CONNECT_WINDOWS_CACHE[key] = res
    return res


class ConnectKState(GameState):
    """Gravity-drop Connect-K on a `rows x cols` board."""

    __slots__ = (
        "rows",
        "cols",
        "win_k",
        "board",
        "heights",
        "_player",
        "moves_played",
        "last_move",
        "_cached_winner",
        "_winner_checked",
        "_col_order",
        "_windows",
    )

    def __init__(
        self,
        rows: int = 6,
        cols: int = 7,
        win_k: int = 4,
        board: Optional[tuple[int, ...]] = None,
        heights: Optional[tuple[int, ...]] = None,
        player: int = 1,
        moves_played: int = 0,
        last_move: Optional[tuple[int, int]] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.win_k = win_k
        self.board = board if board is not None else (0,) * (rows * cols)
        self.heights = heights if heights is not None else (0,) * cols
        self._player = player
        self.moves_played = moves_played
        self.last_move = last_move
        self._cached_winner: Optional[int] = None
        self._winner_checked = False
        self._col_order = _get_col_order(cols)
        self._windows = _get_connect_windows(rows, cols, win_k)

    def state_key(self) -> Hashable:
        return (self.board, self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        return [c for c in range(self.cols) if self.heights[c] < self.rows]

    def order_actions(self, actions: list[Any]) -> list[Any]:
        action_set = set(actions)
        return [c for c in self._col_order if c in action_set]

    def apply_action(self, action: int) -> ConnectKState:
        row_from_bottom = self.heights[action]
        r = self.rows - 1 - row_from_bottom
        idx = r * self.cols + action

        new_board = list(self.board)
        new_board[idx] = self._player
        new_heights = list(self.heights)
        new_heights[action] += 1

        return ConnectKState(
            rows=self.rows,
            cols=self.cols,
            win_k=self.win_k,
            board=tuple(new_board),
            heights=tuple(new_heights),
            player=-self._player,
            moves_played=self.moves_played + 1,
            last_move=(r, action),
        )

    def _compute_winner(self) -> Optional[int]:
        if self._winner_checked:
            return self._cached_winner
        self._winner_checked = True

        if self.last_move is not None:
            lr, lc = self.last_move
            p = self.board[lr * self.cols + lc]
            if p != 0 and self._check_from(lr, lc, p):
                self._cached_winner = p
                return p

        if self.moves_played >= self.rows * self.cols:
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

    def has_immediate_winning_move(self, player: int) -> bool:
        """Fast O(cols) check for whether `player` has an immediate playable win."""
        rows, cols = self.rows, self.cols
        for c in range(cols):
            h = self.heights[c]
            if h >= rows:
                continue
            r = rows - 1 - h
            if self._check_from(r, c, player):
                return True
        return False

    def evaluate(self, player: int) -> float:
        w = self._compute_winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        score = 0.0
        rows, cols, k, b = self.rows, self.cols, self.win_k, self.board
        opp = -player
        center_col = cols // 2

        for r in range(rows):
            cell = b[r * cols + center_col]
            if cell == player:
                score += 4.5
            elif cell == opp:
                score -= 4.5

        own_threats = opp_threats = 0
        own_playable = opp_playable = 0
        own_parity = opp_parity = 0
        heights = self.heights

        for win in self._windows:
            my_cnt = opp_cnt = 0
            empty_idx = -1
            for idx in win:
                cell = b[idx]
                if cell == player:
                    my_cnt += 1
                elif cell == opp:
                    opp_cnt += 1
                else:
                    empty_idx = idx
            if my_cnt > 0 and opp_cnt == 0:
                diag_mult = 1.15 if abs(win[1] - win[0]) in (cols - 1, cols + 1) else 1.0
                if my_cnt == k - 1:
                    own_threats += 1
                    er, ec = divmod(empty_idx, cols)
                    if rows - 1 - heights[ec] == er:
                        own_playable += 1
                    elif rows % 2 == 0:
                        # Classic Connect-4 row parity: P1 favors bottom-up even indices (0,2,4), P2 favors odd (1,3,5)
                        r_bottom = rows - 1 - er
                        if (player == 1 and r_bottom % 2 == 0) or (player == -1 and r_bottom % 2 == 1):
                            own_parity += 1
                score += (10.0 ** (my_cnt - 1)) * diag_mult
            elif opp_cnt > 0 and my_cnt == 0:
                diag_mult = 1.15 if abs(win[1] - win[0]) in (cols - 1, cols + 1) else 1.0
                if opp_cnt == k - 1:
                    opp_threats += 1
                    er, ec = divmod(empty_idx, cols)
                    if rows - 1 - heights[ec] == er:
                        opp_playable += 1
                    elif rows % 2 == 0:
                        r_bottom = rows - 1 - er
                        if (opp == 1 and r_bottom % 2 == 0) or (opp == -1 and r_bottom % 2 == 1):
                            opp_parity += 1
                score -= (10.0 ** (opp_cnt - 1)) * 1.15 * diag_mult

        score += own_playable * 65.0 - opp_playable * 80.0
        score += own_parity * 24.0 - opp_parity * 28.0
        if own_threats >= 2:
            score += 400.0
        if opp_threats >= 2:
            score -= 460.0

        return score
