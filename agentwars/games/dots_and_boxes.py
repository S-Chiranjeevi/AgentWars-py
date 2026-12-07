"""Dots and Boxes (default 3x3 boxes) with extra-turn scoring."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState

_BOX_EDGE_CACHE: dict[tuple[int, int], tuple[tuple[tuple[int, int, int, int], ...], int]] = {}


def _get_box_edges(rows: int, cols: int):
    key = (rows, cols)
    cached = _BOX_EDGE_CACHE.get(key)
    if cached is not None:
        return cached
    # Horizontal edges: (rows + 1) * cols
    # Vertical edges: rows * (cols + 1)
    h_count = (rows + 1) * cols
    total_edges = h_count + rows * (cols + 1)
    boxes: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            top = r * cols + c
            bottom = (r + 1) * cols + c
            left = h_count + r * (cols + 1) + c
            right = left + 1
            boxes.append((top, bottom, left, right))
    res = (tuple(boxes), total_edges)
    _BOX_EDGE_CACHE[key] = res
    return res


class DotsAndBoxesState(GameState):
    """Dots & Boxes on a `rows x cols` grid of boxes (default 3x3 = 24 edges)."""

    __slots__ = ("rows", "cols", "edges", "scores", "_player", "_boxes", "_total_edges")

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        edges: Optional[tuple[int, ...]] = None,
        scores: tuple[int, int] = (0, 0),
        player: int = 1,
    ) -> None:
        self.rows = rows
        self.cols = cols
        boxes, total_edges = _get_box_edges(rows, cols)
        self._boxes = boxes
        self._total_edges = total_edges
        self.edges = edges if edges is not None else (0,) * total_edges
        self.scores = scores
        self._player = player

    def state_key(self) -> Hashable:
        return (self.edges, self.scores, self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        return [i for i, v in enumerate(self.edges) if v == 0]

    def order_actions(self, actions: list[Any]) -> list[Any]:
        # Priority: 1) completes a 3-sided box, 2) safe edge (0 or 1 sides), 3) gives away 3rd side
        edges = self.edges
        edge_max_sides = [0] * self._total_edges
        completes = [0] * self._total_edges
        for box in self._boxes:
            drawn = sum(1 for e in box if edges[e] != 0)
            for e in box:
                if edges[e] == 0:
                    if drawn == 3:
                        completes[e] += 1
                    elif drawn > edge_max_sides[e]:
                        edge_max_sides[e] = drawn

        def rank(e: int) -> int:
            if completes[e]:
                return 100 + completes[e]
            if edge_max_sides[e] <= 1:
                return 10
            return 0  # Leaves 3rd side open for opponent

        return sorted(actions, key=rank, reverse=True)

    def apply_action(self, action: int) -> DotsAndBoxesState:
        new_edges = list(self.edges)
        new_edges[action] = 1
        gained = 0
        for box in self._boxes:
            if action in box and all(new_edges[e] != 0 for e in box):
                gained += 1

        p1, p2 = self.scores
        if gained > 0:
            if self._player == 1:
                p1 += gained
            else:
                p2 += gained
            next_player = self._player  # Extra turn on box completion
        else:
            next_player = -self._player

        return DotsAndBoxesState(
            rows=self.rows,
            cols=self.cols,
            edges=tuple(new_edges),
            scores=(p1, p2),
            player=next_player,
        )

    def is_terminal(self) -> bool:
        return 0 not in self.edges

    def winner(self) -> Optional[int]:
        if not self.is_terminal():
            return None
        p1, p2 = self.scores
        if p1 > p2:
            return 1
        if p2 > p1:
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

        p1, p2 = self.scores
        diff = (p1 - p2) if player == 1 else (p2 - p1)
        three_sided = 0
        two_sided = 0
        for box in self._boxes:
            drawn = sum(1 for e in box if self.edges[e] != 0)
            if drawn == 3:
                three_sided += 1
            elif drawn == 2:
                two_sided += 1

        # Active player immediately captures open 3-sided boxes; having to break
        # into 2-sided chains with zero 3-sided boxes is a subtle disadvantage.
        tempo = three_sided if self._player == player else -three_sided
        chain_penalty = 0.0
        if three_sided == 0 and two_sided > 0:
            safe_left = sum(
                1 for idx, v in enumerate(self.edges)
                if v == 0 and all(
                    idx not in box or sum(1 for e in box if self.edges[e] != 0) <= 1
                    for box in self._boxes
                )
            )
            if safe_left == 0:
                chain_penalty = -10.0 if self._player == player else 10.0

        return diff * 40.0 + tempo * 25.0 + chain_penalty
