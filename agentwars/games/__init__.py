"""Pre-built game adapters for AgentWars."""

from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.grid_k import GridKState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState

__all__ = [
    "BreakthroughState",
    "ConnectKState",
    "DotsAndBoxesState",
    "GridKState",
    "MancalaState",
    "NimState",
    "OthelloState",
]
