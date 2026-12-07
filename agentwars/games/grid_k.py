"""Generalized free-placement Grid K-in-a-row (Tic-Tac-Toe, Gomoku, etc.)."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState


class GridKState(GameState):
    """Free-placement `rows x cols` board where `win_k` in a row wins."""

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        win_k: int = 3,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
        moves_played: int = 0,
        last_move: Optional[int] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.win_k = win_k
        self.board = board if board is not None else (0,) * (rows * cols)
        self._player = player
        self.moves_played = moves_played
        self.last_move = last_move
        self._cached_winner: Optional[int] = None
        self._winner_checked = False

        cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
        self._cell_order = sorted(
            range(rows * cols),
            key=lambda idx: abs(idx // cols - cr) + abs(idx % cols - cc),
        )

    def state_key(self) -> Hashable:
        return (self.board, self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        return [i for i, v in enumerate(self.board) if v == 0]

    def order_actions(self, actions: list[Any]) -> list[Any]:
        action_set = set(actions)
        return [idx for idx in self._cell_order if idx in action_set]

    def apply_action(self, action: int) -> GridKState:
        new_board = list(self.board)
        new_board[action] = self._player
        return GridKState(
            rows=self.rows,
            cols=self.cols,
            win_k=self.win_k,
            board=tuple(new_board),
            player=-self._player,
            moves_played=self.moves_played + 1,
            last_move=action,
        )

    def _compute_winner(self) -> Optional[int]:
        if self._winner_checked:
            return self._cached_winner
        self._winner_checked = True

        if self.last_move is not None:
            r, c = divmod(self.last_move, self.cols)
            p = self.board[self.last_move]
            if p != 0 and self._check_from(r, c, p):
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
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er = r + (k - 1) * dr
                    ec = c + (k - 1) * dc
                    if not (0 <= er < rows and 0 <= ec < cols):
                        continue
                    my_cnt = 0
                    opp_cnt = 0
                    for step in range(k):
                        cell = b[(r + step * dr) * cols + (c + step * dc)]
                        if cell == player:
                            my_cnt += 1
                        elif cell == -player:
                            opp_cnt += 1
                    if my_cnt > 0 and opp_cnt == 0:
                        score += 10.0 ** (my_cnt - 1)
                    elif opp_cnt > 0 and my_cnt == 0:
                        score -= (10.0 ** (opp_cnt - 1)) * 1.15
        return score
