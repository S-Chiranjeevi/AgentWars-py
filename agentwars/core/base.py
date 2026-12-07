"""Core interfaces for AgentWars game states and agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Hashable, Optional


class GameState(ABC):
    """Abstract base class representing a turn-based game state."""

    @abstractmethod
    def state_key(self) -> Hashable:
        """Return a hashable canonical key uniquely representing this state."""

    @abstractmethod
    def current_player(self) -> int:
        """Return the active player ID (conventionally 1 or -1)."""

    @abstractmethod
    def legal_actions(self) -> list[Any]:
        """Return a list of valid actions for the current player."""

    @abstractmethod
    def apply_action(self, action: Any) -> GameState:
        """Return the new GameState resulting from applying `action`."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """Return True if the game has ended."""

    @abstractmethod
    def winner(self) -> Optional[int]:
        """Return winning player ID (1 or -1), 0 for draw, or None if ongoing."""

    @abstractmethod
    def evaluate(self, player: int) -> float:
        """Heuristic evaluation from `player`'s perspective (higher is better)."""

    def order_actions(self, actions: list[Any]) -> list[Any]:
        """Optional domain-specific move ordering (default: unchanged)."""
        return actions


class BaseAgent(ABC):
    """Abstract base class for all AgentWars decision agents."""

    name: str = "BaseAgent"

    @abstractmethod
    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        """Select the best action within `time_limit` seconds."""

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        """Optional hook called after a game finishes for online learning."""
        return None
