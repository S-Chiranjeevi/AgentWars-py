"""Othello / Reversi game state (supports 6x6 and 8x8)."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState

_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_OTHELLO_GEOM_CACHE: dict[int, tuple[tuple[int, ...], tuple[tuple[int, tuple[int, ...]], ...], tuple[int, ...]]] = {}


def _get_othello_geom(size: int):
    cached = _OTHELLO_GEOM_CACHE.get(size)
    if cached is not None:
        return cached
    corners = (0, size - 1, size * (size - 1), size * size - 1)
    # Map each corner to its adjacent X-square and C-squares (danger squares when corner is empty)
    corner_adj = (
        (0, (1, size, size + 1)),
        (size - 1, (size - 2, 2 * size - 1, 2 * size - 2)),
        (size * (size - 1), (size * (size - 2), size * (size - 2) + 1, size * (size - 1) + 1)),
        (size * size - 1, (size * size - 2, size * (size - 1) - 1, size * (size - 1) - 2)),
    )
    bad_set = {sq for _, adj in corner_adj for sq in adj}
    corner_set = set(corners)
    edges = tuple(
        i
        for i in range(size * size)
        if i not in corner_set
        and i not in bad_set
        and (i < size or i >= size * (size - 1) or i % size == 0 or i % size == size - 1)
    )
    geom = (corners, corner_adj, edges)
    _OTHELLO_GEOM_CACHE[size] = geom
    return geom


class OthelloState(GameState):
    """Standard Othello/Reversi on an even `size x size` board (default 6x6)."""

    def __init__(
        self,
        size: int = 6,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
        consecutive_passes: int = 0,
    ) -> None:
        self.size = size
        if board is None:
            b = [0] * (size * size)
            mid = size // 2
            b[(mid - 1) * size + (mid - 1)] = -1
            b[(mid - 1) * size + mid] = 1
            b[mid * size + (mid - 1)] = 1
            b[mid * size + mid] = -1
            self.board = tuple(b)
        else:
            self.board = board
        self._player = player
        self.consecutive_passes = consecutive_passes
        self._legal_cache: Optional[list[int]] = None

    def state_key(self) -> Hashable:
        return (self.board, self._player)

    def current_player(self) -> int:
        return self._player

    def _flips_for(self, idx: int, player: int) -> list[int]:
        if self.board[idx] != 0:
            return []
        size = self.size
        r, c = divmod(idx, size)
        opp = -player
        all_flips: list[int] = []
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            line: list[int] = []
            while 0 <= nr < size and 0 <= nc < size:
                pos = nr * size + nc
                cell = self.board[pos]
                if cell == opp:
                    line.append(pos)
                elif cell == player:
                    if line:
                        all_flips.extend(line)
                    break
                else:
                    break
                nr += dr
                nc += dc
        return all_flips

    def legal_actions(self) -> list[int]:
        if self._legal_cache is not None:
            return self._legal_cache
        moves = [
            i for i in range(self.size * self.size) if self._flips_for(i, self._player)
        ]
        if not moves:
            moves = [-1]
        self._legal_cache = moves
        return moves

    def order_actions(self, actions: list[Any]) -> list[Any]:
        corners, corner_adj, edges = _get_othello_geom(self.size)
        corner_set = set(corners)
        edge_set = set(edges)
        danger_set = {
            sq for corner, adj in corner_adj if self.board[corner] == 0 for sq in adj
        }

        def rank(a: Any) -> int:
            if a in corner_set:
                return 4
            if a in edge_set:
                return 3
            if a in danger_set:
                return 0
            return 2

        return sorted(actions, key=rank, reverse=True)

    def apply_action(self, action: int) -> OthelloState:
        if action == -1:
            return OthelloState(
                size=self.size,
                board=self.board,
                player=-self._player,
                consecutive_passes=self.consecutive_passes + 1,
            )
        flips = self._flips_for(action, self._player)
        new_board = list(self.board)
        new_board[action] = self._player
        for pos in flips:
            new_board[pos] = self._player
        return OthelloState(
            size=self.size,
            board=tuple(new_board),
            player=-self._player,
            consecutive_passes=0,
        )

    def is_terminal(self) -> bool:
        if self.consecutive_passes >= 2:
            return True
        if 0 not in self.board:
            return True
        has_cur = any(self._flips_for(i, self._player) for i in range(self.size * self.size))
        if has_cur:
            return False
        has_opp = any(self._flips_for(i, -self._player) for i in range(self.size * self.size))
        return not has_opp

    def winner(self) -> Optional[int]:
        if not self.is_terminal():
            return None
        diff = sum(self.board)
        if diff > 0:
            return 1
        if diff < 0:
            return -1
        return 0

    def evaluate(self, player: int) -> float:
        w = self.winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        corners, corner_adj, edges = _get_othello_geom(self.size)
        b = self.board
        opp = -player

        # 1. Corner ownership
        score = sum(b[c] * player for c in corners) * 45.0

        # 2. X/C-square penalty when adjacent corner is still empty
        for corner, adj in corner_adj:
            if b[corner] == 0:
                for sq in adj:
                    if b[sq] == player:
                        score -= 14.0
                    elif b[sq] == opp:
                        score += 14.0

        # 3. Stable outer edges
        score += sum(b[e] * player for e in edges) * 4.5

        # 4. Mobility (moves available) matters most before late endgame
        empty_count = b.count(0)
        if empty_count > 6:
            my_mob = sum(1 for i in range(self.size * self.size) if self._flips_for(i, player))
            opp_mob = sum(1 for i in range(self.size * self.size) if self._flips_for(i, opp))
            score += (my_mob - opp_mob) * 4.0
            # Slightly prefer fewer discs early to keep frontier flexibility
            score -= sum(b) * player * 0.5
        else:
            score += sum(b) * player * 3.0

        return score
