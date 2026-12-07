"""Multi-heap Nim combinatorial logic game."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState


class NimState(GameState):
    """Standard Misere/Normal Nim (normal play: taking last stone wins)."""

    __slots__ = ("heaps", "_player")

    def __init__(
        self,
        heaps: tuple[int, ...] = (3, 5, 7),
        player: int = 1,
    ) -> None:
        self.heaps = heaps
        self._player = player

    def state_key(self) -> Hashable:
        return (tuple(sorted(self.heaps)), self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[tuple[int, int]]:
        actions: list[tuple[int, int]] = []
        for idx, count in enumerate(self.heaps):
            for take in range(1, count + 1):
                actions.append((idx, take))
        return actions

    def order_actions(self, actions: list[Any]) -> list[Any]:
        # Prefer moves that leave nim-sum == 0 (winning Sprague-Grundy position)
        nim_sum = 0
        for h in self.heaps:
            nim_sum ^= h

        def score(act: tuple[int, int]) -> int:
            idx, take = act
            new_h = self.heaps[idx] - take
            new_xor = nim_sum ^ self.heaps[idx] ^ new_h
            return 100 if new_xor == 0 else -take

        return sorted(actions, key=score, reverse=True)

    def apply_action(self, action: tuple[int, int]) -> NimState:
        idx, take = action
        new_heaps = list(self.heaps)
        new_heaps[idx] -= take
        return NimState(heaps=tuple(new_heaps), player=-self._player)

    def is_terminal(self) -> bool:
        return sum(self.heaps) == 0

    def winner(self) -> Optional[int]:
        if not self.is_terminal():
            return None
        # The player who just took the last stone (opposite of current_player) wins
        return -self._player

    def evaluate(self, player: int) -> float:
        if self.is_terminal():
            return 1_000_000.0 if self.winner() == player else -1_000_000.0
        nim_sum = 0
        for h in self.heaps:
            nim_sum ^= h
        # Non-zero nim-sum on active player's turn is a forced win!
        active_wins = nim_sum != 0
        if self._player == player:
            return 500.0 if active_wins else -500.0
        return -500.0 if active_wins else 500.0
