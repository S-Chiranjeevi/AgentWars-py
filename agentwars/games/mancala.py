"""Mancala / Kalah (6 pits per side, 4 stones each) with extra turns & captures."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState


class MancalaState(GameState):
    """Board layout: indices 0..5 (P1 pits), 6 (P1 store), 7..12 (P2 pits), 13 (P2 store)."""

    __slots__ = ("pits", "_player")

    def __init__(
        self,
        pits: Optional[tuple[int, ...]] = None,
        player: int = 1,
    ) -> None:
        if pits is None:
            self.pits = (4, 4, 4, 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 0)
        else:
            self.pits = pits
        self._player = player

    def state_key(self) -> Hashable:
        return (self.pits, self._player)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        offset = 0 if self._player == 1 else 7
        return [offset + i for i in range(6) if self.pits[offset + i] > 0]

    def order_actions(self, actions: list[Any]) -> list[Any]:
        my_store = 6 if self._player == 1 else 13
        offset = 0 if self._player == 1 else 7

        def rank(pit: int) -> int:
            stones = self.pits[pit]
            landing = (pit + stones) % 14
            if landing == my_store:
                return 100  # Extra turn
            if offset <= landing < offset + 6 and self.pits[landing] == 0:
                return 50 + self.pits[12 - landing]  # Capture
            return stones

        return sorted(actions, key=rank, reverse=True)

    def apply_action(self, action: int) -> MancalaState:
        b = list(self.pits)
        stones = b[action]
        b[action] = 0
        my_store = 6 if self._player == 1 else 13
        opp_store = 13 if self._player == 1 else 6
        offset = 0 if self._player == 1 else 7

        idx = action
        while stones > 0:
            idx = (idx + 1) % 14
            if idx == opp_store:
                continue
            b[idx] += 1
            stones -= 1

        # Capture if last stone landed in own empty pit and opposite has stones
        if offset <= idx < offset + 6 and b[idx] == 1:
            opp_pit = 12 - idx
            if b[opp_pit] > 0:
                b[my_store] += b[opp_pit] + 1
                b[opp_pit] = 0
                b[idx] = 0

        # Check if either side is now empty -> sweep remaining stones to respective store
        p1_rem = sum(b[0:6])
        p2_rem = sum(b[7:13])
        if p1_rem == 0 or p2_rem == 0:
            b[6] += p1_rem
            b[13] += p2_rem
            for i in range(6):
                b[i] = 0
                b[7 + i] = 0

        next_player = self._player if idx == my_store and not (p1_rem == 0 or p2_rem == 0) else -self._player
        return MancalaState(pits=tuple(b), player=next_player)

    def is_terminal(self) -> bool:
        return sum(self.pits[0:6]) == 0 or sum(self.pits[7:13]) == 0

    def winner(self) -> Optional[int]:
        if not self.is_terminal():
            return None
        p1 = self.pits[6] + sum(self.pits[0:6])
        p2 = self.pits[13] + sum(self.pits[7:13])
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

        p1_store, p2_store = self.pits[6], self.pits[13]
        p1_side, p2_side = sum(self.pits[0:6]), sum(self.pits[7:13])
        store_diff = (p1_store - p2_store) if player == 1 else (p2_store - p1_store)
        side_diff = (p1_side - p2_side) if player == 1 else (p2_side - p1_side)

        # Bonus for guaranteed extra-turn threats & direct capture setups
        my_off = 0 if player == 1 else 7
        my_store = 6 if player == 1 else 13
        extra_turns = 0
        capture_pot = 0.0
        for i in range(6):
            st = self.pits[my_off + i]
            if st > 0:
                landing = (my_off + i + st) % 14
                if landing == my_store:
                    extra_turns += 1
                elif my_off <= landing < my_off + 6 and self.pits[landing] == 0:
                    opp_stones = self.pits[12 - landing]
                    if opp_stones > 0:
                        capture_pot += opp_stones * 2.5
        return store_diff * 14.0 + side_diff * 2.5 + extra_turns * 7.0 + capture_pot
