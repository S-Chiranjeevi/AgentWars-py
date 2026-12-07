"""Hybrid portfolio agent combining Alpha-Beta, Exact Endgame Solver, MCTS, and Memory."""

from __future__ import annotations

import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.metrics import SearchMetrics
from agentwars.core.minimax import AlphaBetaAgent

_TACTICAL_EXACT_GAMES = frozenset({"NimState", "MancalaState", "DotsAndBoxesState"})
_HIGH_BRANCH_GAMES = frozenset({"OthelloState", "BreakthroughState"})


def _estimate_remaining_plies(state: GameState, num_actions: int) -> int:
    """Estimate remaining plies/empty slots to distinguish true endgames from narrow openings."""
    if hasattr(state, "board") and isinstance(state.board, (tuple, list)):
        return state.board.count(0)
    if hasattr(state, "edges") and isinstance(state.edges, (tuple, list)):
        return state.edges.count(0)
    if hasattr(state, "heaps") and isinstance(state.heaps, (tuple, list)):
        return sum(state.heaps)
    return num_actions


class HybridPortfolioAgent(BaseAgent):
    """Game-family-aware portfolio: Exact Endgame Solver, Alpha-Beta (PVS+LMR), and MCTS."""

    def __init__(
        self,
        name: str = "HybridChampion",
        max_depth: int = 12,
        mcts_branch_threshold: int = 64,
        endgame_threshold: int = 10,
        memory: Optional[ExperienceMemory] = None,
    ) -> None:
        self.name = name
        self.memory = memory if memory is not None else ExperienceMemory()
        self.mcts_branch_threshold = mcts_branch_threshold
        self.endgame_threshold = endgame_threshold
        self.alphabeta = AlphaBetaAgent(
            name=f"{name}-AB", max_depth=max_depth, memory=self.memory
        )
        self.endgame_solver = AlphaBetaAgent(
            name=f"{name}-ExactEndgame", max_depth=64, memory=self.memory
        )
        self.mcts = MCTSAgent(name=f"{name}-MCTS", memory=self.memory)
        self.last_search = SearchMetrics(engine="hybrid")
        from agentwars.core.opponents import OpponentTracker

        self.opponent_tracker = OpponentTracker()
        self.current_style: str = "solid"
        self._last_my_state: Optional[GameState] = None
        self._last_my_action: Any = None

    def _update_opponent_model(self, state: GameState) -> None:
        if self._last_my_state is None or self._last_my_action is None:
            return
        try:
            after_me = self._last_my_state.apply_action(self._last_my_action)
        except Exception:
            return
        if after_me.is_terminal() or after_me.current_player() == state.current_player():
            return

        opp_legal = after_me.legal_actions()
        last_move = getattr(state, "last_move", None)
        if last_move is not None and last_move in opp_legal:
            try:
                if after_me.apply_action(last_move).state_key() == state.state_key():
                    self.opponent_tracker.observe(after_me, last_move)
                    self.current_style = self.opponent_tracker.recommended_style()
                    return
            except Exception:
                pass

        target_key = state.state_key()
        for cand in after_me.order_actions(opp_legal)[:16]:
            try:
                if after_me.apply_action(cand).state_key() == target_key:
                    self.opponent_tracker.observe(after_me, cand)
                    self.current_style = self.opponent_tracker.recommended_style()
                    return
            except Exception:
                continue

    def _select_agent(self, state: GameState, actions: list[Any], time_limit: float) -> BaseAgent:
        num_actions = len(actions)
        remaining = _estimate_remaining_plies(state, num_actions)

        # 1. Exact Endgame Solver when <= endgame_threshold plies/empties remain
        if remaining <= self.endgame_threshold and num_actions <= self.endgame_threshold:
            return self.endgame_solver

        # 2. Extra-turn / Nim-like tactical games always use AlphaBeta
        cls_name = type(state).__name__
        if cls_name in _TACTICAL_EXACT_GAMES:
            return self.alphabeta

        eff_threshold = (
            max(16, self.mcts_branch_threshold - 8)
            if self.current_style == "sharp"
            else self.mcts_branch_threshold
        )

        # 3. High-branching positional games route to MCTS in opening/midgame
        if cls_name in _HIGH_BRANCH_GAMES:
            threshold = min(eff_threshold, 16)
            if num_actions > threshold and time_limit >= 0.4:
                return self.mcts
            return self.alphabeta

        # 4. General grid/board games: MCTS above branch threshold, else AlphaBeta
        if num_actions > eff_threshold and time_limit >= 0.4:
            return self.mcts
        return self.alphabeta

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        started = time.perf_counter()
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            self.last_search = SearchMetrics(
                engine="trivial", elapsed_seconds=time.perf_counter() - started
            )
            self._last_my_state = state
            self._last_my_action = actions[0]
            return actions[0]

        self._update_opponent_model(state)
        agent = self._select_agent(state, actions, time_limit)
        action = agent.choose_action(state, valid_actions=actions, time_limit=time_limit)
        self._last_my_state = state
        self._last_my_action = action
        metrics = agent.last_search
        engine_label = (
            "exact_endgame" if agent is self.endgame_solver else metrics.engine
        )
        self.last_search = SearchMetrics(
            engine=engine_label,
            nodes=metrics.nodes,
            completed_depth=metrics.completed_depth,
            iterations=metrics.iterations,
            elapsed_seconds=time.perf_counter() - started,
        )
        return action

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
        self.opponent_tracker.reset()
        self.current_style = "solid"
        self._last_my_state = None
        self._last_my_action = None
