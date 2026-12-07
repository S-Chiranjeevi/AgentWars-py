"""Self-play arena, tournament runner, and latency/learning benchmarker."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState


@dataclass
class ArenaStats:
    games: int
    p1_wins: int
    p2_wins: int
    draws: int
    p1_avg_ms: float
    p1_max_ms: float
    p2_avg_ms: float
    p2_max_ms: float

    @property
    def p1_win_rate(self) -> float:
        return (self.p1_wins + 0.5 * self.draws) / max(1, self.games)


def play_match(
    initial_state_fn: Callable[[], GameState],
    agent_p1: BaseAgent,
    agent_p2: BaseAgent,
    time_limit: float = 0.25,
    learn: bool = True,
) -> tuple[Optional[int], list[float], list[float]]:
    """Play a single game between agent_p1 (player 1) and agent_p2 (player -1)."""
    state = initial_state_fn()
    history: list[tuple[Hashable, Any, int]] = []
    p1_times: list[float] = []
    p2_times: list[float] = []

    while not state.is_terminal():
        player = state.current_player()
        valid = state.legal_actions()
        agent = agent_p1 if player == 1 else agent_p2

        t0 = time.perf_counter()
        action = agent.choose_action(state, valid_actions=valid, time_limit=time_limit)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if action not in valid:
            raise AssertionError(
                f"{agent.name} chose illegal action {action!r} from {valid!r}"
            )

        if player == 1:
            p1_times.append(dt_ms)
        else:
            p2_times.append(dt_ms)

        history.append((state.state_key(), action, player))
        state = state.apply_action(action)

    winner = state.winner()
    if learn:
        agent_p1.on_game_end(history, winner, 1)
        agent_p2.on_game_end(history, winner, -1)

    return winner, p1_times, p2_times


def run_arena(
    initial_state_fn: Callable[[], GameState],
    agent_a: BaseAgent,
    agent_b: BaseAgent,
    num_games: int = 10,
    time_limit: float = 0.25,
    learn: bool = True,
) -> ArenaStats:
    """Run `num_games` alternating sides to eliminate first-player bias."""
    a_wins = 0
    b_wins = 0
    draws = 0
    a_times: list[float] = []
    b_times: list[float] = []

    for g in range(num_games):
        a_is_p1 = (g % 2) == 0
        if a_is_p1:
            winner, t1, t2 = play_match(
                initial_state_fn, agent_a, agent_b, time_limit=time_limit, learn=learn
            )
            a_times.extend(t1)
            b_times.extend(t2)
            if winner == 1:
                a_wins += 1
            elif winner == -1:
                b_wins += 1
            else:
                draws += 1
        else:
            winner, t1, t2 = play_match(
                initial_state_fn, agent_b, agent_a, time_limit=time_limit, learn=learn
            )
            b_times.extend(t1)
            a_times.extend(t2)
            if winner == -1:
                a_wins += 1
            elif winner == 1:
                b_wins += 1
            else:
                draws += 1

    return ArenaStats(
        games=num_games,
        p1_wins=a_wins,
        p2_wins=b_wins,
        draws=draws,
        p1_avg_ms=sum(a_times) / max(1, len(a_times)),
        p1_max_ms=max(a_times) if a_times else 0.0,
        p2_avg_ms=sum(b_times) / max(1, len(b_times)),
        p2_max_ms=max(b_times) if b_times else 0.0,
    )
