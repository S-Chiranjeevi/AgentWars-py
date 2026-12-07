"""Search helpers for the official sequential-turn AgentWars Python SDK."""

from __future__ import annotations

import time
from typing import Any

SIZE = 9
CELL_COUNT = SIZE * SIZE
ALL = (1 << CELL_COUNT) - 1
DELTAS: dict[str, tuple[int, int]] = {
    "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
    "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
}


def _neighbors(cell: int) -> int:
    r, c = divmod(cell, SIZE)
    mask = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            nr, nc = r + dr, c + dc
            if (dr or dc) and 0 <= nr < SIZE and 0 <= nc < SIZE:
                mask |= 1 << (nr * SIZE + nc)
    return mask


NEIGHBORS = tuple(_neighbors(i) for i in range(CELL_COUNT))


def _bit(pos: tuple[int, int]) -> int:
    return 1 << (pos[0] * SIZE + pos[1])


def _cells(coords: Any) -> int:
    mask = 0
    for r, c in coords:
        if 0 <= r < SIZE and 0 <= c < SIZE:
            mask |= 1 << (r * SIZE + c)
    return mask


def _expand(mask: int) -> int:
    result = 0
    while mask:
        bit = mask & -mask
        result |= NEIGHBORS[bit.bit_length() - 1]
        mask ^= bit
    return result


def _reachable(start: int, passable: int) -> int:
    seen = start
    frontier = start
    while frontier:
        nxt = _expand(frontier) & passable & ~seen
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
    return seen


def _territory_score(my_pos: int, opp_pos: int, blocked: int) -> float:
    passable = ALL & ~blocked
    my_reach = _reachable(1 << my_pos, passable | (1 << my_pos))
    opp_reach = _reachable(1 << opp_pos, passable | (1 << opp_pos))
    my_area = my_reach.bit_count()
    opp_area = opp_reach.bit_count()
    my_front = NEIGHBORS[my_pos] & passable
    opp_front = NEIGHBORS[opp_pos] & passable
    center_bonus = 2 * (max(abs(my_pos // SIZE - 4), abs(my_pos % SIZE - 4)) - max(abs(opp_pos // SIZE - 4), abs(opp_pos % SIZE - 4)))
    return 8.0 * (my_area - opp_area) + 2.5 * (my_front.bit_count() - opp_front.bit_count()) + center_bonus


class SequentialIsolationSearch:
    """Deterministic alternating-turn maximin search over the SDK board state."""

    def __init__(self) -> None:
        self.nodes = 0
        self.deadline = 0.0
        self.tt: dict[tuple[int, int, int, int, int], float] = {}
        self._me = 0

    @staticmethod
    def update_belief(state: Any, match_state: dict[str, Any]) -> list[int]:
        board = state.board
        if board.opp is not None:
            candidates = [_bit(board.opp)]
        else:
            old = match_state.get("opp_candidates", [_bit(board.opp_last_seen)] if board.opp_last_seen else [])
            candidates = []
            passable = ALL & ~(_cells(board.obstacles) | _cells(board.trails) | _bit(board.pos))
            # Client memory marks the whole current 5x5 view; an unseen opponent
            # cannot occupy any cell in that view.
            visible = 0
            r0, c0 = board.pos
            for r in range(max(0, r0 - 2), min(SIZE, r0 + 3)):
                for c in range(max(0, c0 - 2), min(SIZE, c0 + 3)):
                    visible |= _bit((r, c))
            previous = 0
            for b in old:
                previous |= b
            m = _expand(previous) if previous else _bit(board.opp_last_seen) if board.opp_last_seen else 0
            m &= passable & ~visible
            while m:
                bit = m & -m
                candidates.append(bit)
                m ^= bit
            if not candidates:
                # Preserve uncertainty rather than inventing an exact location.
                m = ALL & ~(_cells(board.obstacles) | _cells(board.trails) | _bit(board.pos) | visible)
                while m:
                    bit = m & -m
                    candidates.append(bit)
                    m ^= bit
        match_state["opp_candidates"] = candidates
        return candidates

    def choose(self, state: Any, match_state: dict[str, Any], time_limit: float = 1.75) -> str | None:
        legal = state.board.legal_moves()
        if not legal:
            return None
        self._me = 0 if state.board.you == "A" else 1
        my_pos = _bit(state.pos).bit_length() - 1
        blocked = _cells(state.board.obstacles) | _cells(state.board.trails)
        candidates = self.update_belief(state, match_state)
        if not candidates:
            candidates = [_bit(state.board.opp_last_seen)] if state.board.opp_last_seen else []
        candidate_cells = [b.bit_length() - 1 for b in candidates if b]
        if not candidate_cells:
            candidate_cells = [40]
        candidate_cells.sort(
            key=lambda c: (
                max(abs(c // SIZE - my_pos // SIZE), abs(c % SIZE - my_pos % SIZE)),
                max(abs(c // SIZE - 4), abs(c % SIZE - 4)),
            )
        )

        # Root directions must come from the SDK's own legal move validator.
        root_moves: list[tuple[str, int]] = []
        for direction in legal:
            target = state.board.simulate_move(direction)
            if target is not None:
                dest = target[0] * SIZE + target[1]
                # If the opponent is hidden, avoid any destination in its
                # current belief set; the server can reject a blind collision.
                if state.board.opp is None and (1 << dest) in candidates:
                    continue
                root_moves.append((direction, dest))
        if not root_moves:
            return legal[0]

        self.deadline = time.perf_counter() + max(0.01, time_limit)
        self.nodes = 0
        self.tt.clear()
        chosen = root_moves[0][0]
        best = -1e30
        for depth in range(1, 9):
            try:
                depth_best = -1e30
                depth_move = chosen
                for direction, dest in root_moves:
                    worst_hypothesis = 1e30
                    for opp_pos in candidate_cells[:8]:
                        if time.perf_counter() >= self.deadline:
                            raise TimeoutError
                        if dest == opp_pos:
                            # A blind collision is a real loss of tempo and square.
                            score = self._territory_after_collision(my_pos, opp_pos, blocked, dest)
                        else:
                            after = blocked | (1 << my_pos)
                            score = self._search(dest, opp_pos, after, actor=1, depth=depth, alpha=-1e30, beta=1e30)
                        worst_hypothesis = min(worst_hypothesis, score)
                    if worst_hypothesis > depth_best:
                        depth_best, depth_move = worst_hypothesis, direction
                chosen, best = depth_move, depth_best
                if abs(best) > 100_000:
                    break
            except TimeoutError:
                break
        return chosen if chosen in legal else legal[0]

    def _territory_after_collision(self, my_pos: int, opp_pos: int, blocked: int, cell: int) -> float:
        return _territory_score(my_pos, opp_pos, blocked | (1 << cell)) - 2.0

    def _search(self, my_pos: int, opp_pos: int, trails: int, actor: int, depth: int, alpha: float, beta: float) -> float:
        self.nodes += 1
        if self.nodes % 32 == 0 and time.perf_counter() >= self.deadline:
            raise TimeoutError
        if depth <= 0:
            return _territory_score(my_pos, opp_pos, trails)
        key = (my_pos, opp_pos, trails, actor, depth)
        cached = self.tt.get(key)
        if cached is not None:
            return cached
        occupied = (1 << my_pos) | (1 << opp_pos)
        blocked = trails | occupied
        pos = my_pos if actor == 0 else opp_pos
        moves = NEIGHBORS[pos] & ~blocked
        if not moves:
            return -1_000_000.0 if actor == 0 else 1_000_000.0
        maximizing = actor == 0
        best = -1e30 if maximizing else 1e30
        while moves:
            bit = moves & -moves
            dest = bit.bit_length() - 1
            moves ^= bit
            if actor == 0:
                value = self._search(dest, opp_pos, trails | (1 << my_pos), 1, depth - 1, alpha, beta)
            else:
                value = self._search(my_pos, dest, trails | (1 << opp_pos), 0, depth - 1, alpha, beta)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                break
        # Cache only completed, unpruned values.
        if alpha < beta:
            self.tt[key] = best
        return best
