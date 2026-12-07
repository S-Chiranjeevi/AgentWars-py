"""Baseline agents for benchmarking and self-play."""

from __future__ import annotations

import math
import random
from typing import Any, Optional

from agentwars.core.base import BaseAgent, GameState


class RandomAgent(BaseAgent):
    """Selects a uniformly random valid action."""

    def __init__(self, name: str = "RandomAgent", seed: Optional[int] = None) -> None:
        self.name = name
        self._rng = random.Random(seed)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        return self._rng.choice(actions)


class GreedyHeuristicAgent(BaseAgent):
    """1-ply lookahead agent that picks immediate wins or highest heuristic."""

    def __init__(self, name: str = "GreedyAgent") -> None:
        self.name = name

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        player = state.current_player()
        best_act = actions[0]
        best_val = -math.inf

        for act in actions:
            nxt = state.apply_action(act)
            if nxt.is_terminal():
                w = nxt.winner()
                if w == player:
                    return act
                val = 0.0 if (w == 0 or w is None) else -1_000_000.0
            else:
                val = nxt.evaluate(player)
            if val > best_val:
                best_val = val
                best_act = act

        return best_act
