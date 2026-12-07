"""Breakthrough (simplified chess-like pawn race on a 6x6 board)."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState


class BreakthroughState(GameState):
    """6x6 Breakthrough: Player 1 moves down (+row), Player -1 moves up (-row)."""

    __slots__ = ("rows", "cols", "board", "_player", "_cached_winner", "_winner_checked")

    def __init__(
        self,
        rows: int = 6,
        cols: int = 6,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
    ) -> None:
        self.rows = rows
        self.cols = cols
        if board is None:
            b = [0] * (rows * cols)
            for c in range(cols):
                b[c] = 1
                b[cols + c] = 1
                b[(rows - 2) * cols + c] = -1
                b[(rows - 1) * cols + c] = -1
            self.board = tuple(b)
        else:
            self.board = board
        self._player = player
        self._cached_winner: Optional[int] = None
        self._winner_checked = False

    def state_key(self) -> Hashable:
        return (self.board, self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[tuple[int, int]]:
        if self.is_terminal():
            return []
        rows, cols, b, p = self.rows, self.cols, self.board, self._player
        dr = 1 if p == 1 else -1
        moves: list[tuple[int, int]] = []
        for idx, cell in enumerate(b):
            if cell != p:
                continue
            r, c = divmod(idx, cols)
            nr = r + dr
            if not (0 <= nr < rows):
                continue
            # Forward straight (only if empty)
            fwd = nr * cols + c
            if b[fwd] == 0:
                moves.append((idx, fwd))
            # Diagonal forward (empty or capture opponent)
            for dc in (-1, 1):
                nc = c + dc
                if 0 <= nc < cols:
                    diag = nr * cols + nc
                    if b[diag] != p:
                        moves.append((idx, diag))
        return moves

    def order_actions(self, actions: list[Any]) -> list[Any]:
        b, p, cols, rows = self.board, self._player, self.cols, self.rows
        target_row = rows - 1 if p == 1 else 0

        def priority(mv: tuple[int, int]) -> tuple[int, int]:
            _, dst = mv
            r = dst // cols
            is_win = 1 if r == target_row else 0
            is_cap = 1 if b[dst] == -p else 0
            adv = r if p == 1 else (rows - 1 - r)
            return (is_win * 100 + is_cap * 10, adv)

        return sorted(actions, key=priority, reverse=True)

    def apply_action(self, action: tuple[int, int]) -> BreakthroughState:
        src, dst = action
        new_board = list(self.board)
        new_board[dst] = new_board[src]
        new_board[src] = 0
        return BreakthroughState(
            rows=self.rows,
            cols=self.cols,
            board=tuple(new_board),
            player=-self._player,
        )

    def _compute_winner(self) -> Optional[int]:
        if self._winner_checked:
            return self._cached_winner
        self._winner_checked = True

        cols, rows, b = self.cols, self.rows, self.board
        # Reaching opposite back rank wins
        for c in range(cols):
            if b[(rows - 1) * cols + c] == 1:
                self._cached_winner = 1
                return 1
            if b[c] == -1:
                self._cached_winner = -1
                return -1

        p1_count = b.count(1)
        p2_count = b.count(-1)
        if p1_count == 0:
            self._cached_winner = -1
            return -1
        if p2_count == 0:
            self._cached_winner = 1
            return 1

        self._cached_winner = None
        return None

    def is_terminal(self) -> bool:
        return self._compute_winner() is not None

    def winner(self) -> Optional[int]:
        return self._compute_winner()

    def evaluate(self, player: int) -> float:
        w = self._compute_winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            return -1_000_000.0

        rows, cols, b = self.rows, self.cols, self.board
        score = 0.0
        for idx, cell in enumerate(b):
            if cell == 0:
                continue
            r, c = divmod(idx, cols)
            adv = r if cell == 1 else (rows - 1 - r)
            # Material + exponential advancement danger bonus
            val = 30.0 + adv * adv * 3.5
            if adv == rows - 2:
                val += 75.0  # One step away from promotion win
            elif adv == 0:
                val += 8.0  # Home-rank guard defends against opponent breakthroughs

            # Check if pawn is passed/unblocked on the three forward files
            opp = -cell
            step = 1 if cell == 1 else -1
            blocked = False
            rr = r + step
            while 0 <= rr < rows:
                for cc in (c - 1, c, c + 1):
                    if 0 <= cc < cols and b[rr * cols + cc] == opp:
                        blocked = True
                        break
                if blocked:
                    break
                rr += step
            if not blocked:
                val += 45.0 + adv * 6.0

            if cell == player:
                score += val
            else:
                score -= val * 1.05
        return score
