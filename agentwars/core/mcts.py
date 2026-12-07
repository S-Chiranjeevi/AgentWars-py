"""Time-budgeted MCTS with RAVE/AMAF, Progressive Widening, and tactical rollouts."""

from __future__ import annotations

import math
import random
import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory
from agentwars.core.metrics import SearchMetrics


class _MCTSNode:
    __slots__ = (
        "state",
        "parent",
        "action",
        "player_who_moved",
        "children",
        "untried_actions",
        "wins",
        "visits",
        "amaf_wins",
        "amaf_visits",
    )

    def __init__(
        self,
        state: GameState,
        parent: Optional[_MCTSNode] = None,
        action: Any = None,
        player_who_moved: Optional[int] = None,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.player_who_moved = player_who_moved
        self.children: list[_MCTSNode] = []
        self.untried_actions: list[Any] = (
            []
            if state.is_terminal()
            else list(reversed(state.order_actions(state.legal_actions())))
        )
        self.wins: float = 0.0
        self.visits: int = 0
        self.amaf_wins: dict[Any, float] = {}
        self.amaf_visits: dict[Any, int] = {}

    def ucb1_select(self, exploration: float, rave_equiv: float = 300.0) -> _MCTSNode:
        log_n = math.log(max(1, self.visits))
        amaf_w = self.amaf_wins
        amaf_v = self.amaf_visits

        def _score(c: _MCTSNode) -> float:
            q = c.wins / c.visits
            u = exploration * math.sqrt(log_n / c.visits)
            an = amaf_v.get(c.action, 0)
            if an > 0:
                aq = amaf_w.get(c.action, 0.0) / an
                beta = an / (c.visits + an + 4.0 * c.visits * an / rave_equiv)
                return (1.0 - beta) * q + beta * aq + u
            return q + u

        return max(self.children, key=_score)


class MCTSAgent(BaseAgent):
    """RAVE + Progressive Widening MCTS agent for high-branching-factor games."""

    def __init__(
        self,
        name: str = "MCTSAgent",
        exploration: float = 1.414,
        rollout_depth: int = 40,
        rave_equiv: float = 300.0,
        pw_coeff: float = 2.0,
        pw_alpha: float = 0.5,
        memory: Optional[ExperienceMemory] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.name = name
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.rave_equiv = rave_equiv
        self.pw_coeff = pw_coeff
        self.pw_alpha = pw_alpha
        self.memory = memory if memory is not None else ExperienceMemory()
        self._rng = random.Random(seed)
        self.last_search = SearchMetrics(engine="mcts")

    def _record_search(self, started: float, iterations: int) -> None:
        elapsed = time.perf_counter() - started
        self.last_search = SearchMetrics(
            engine="mcts",
            iterations=iterations,
            elapsed_seconds=elapsed,
        )

    def _max_children(self, visits: int) -> int:
        return max(2, int(self.pw_coeff * (max(1, visits) ** self.pw_alpha)))

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        started = time.perf_counter()
        iterations = 0
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            self._record_search(started, iterations)
            return actions[0]

        safety_buffer = min(0.15, max(0.05, time_limit * 0.05))
        deadline = started + max(0.0, time_limit - safety_buffer)
        root_player = state.current_player()
        root_key = state.state_key()

        # Immediate 1-ply win check
        for act in state.order_actions(actions):
            if time.perf_counter() >= deadline:
                self._record_search(started, iterations)
                return actions[0]
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == root_player:
                self._record_search(started, iterations)
                return act

        root = _MCTSNode(state=state)

        # 1. Filter out known fatal mistakes if safe alternatives exist
        safe = [a for a in root.untried_actions if not self.memory.is_known_mistake(root_key, a)]
        if safe:
            root.untried_actions = safe

        # 2. Root forced-defense filter: eliminate moves allowing immediate 1-ply opponent win
        if len(root.untried_actions) > 1:
            non_losing = []
            for act in root.untried_actions:
                if time.perf_counter() >= deadline:
                    break
                nxt = state.apply_action(act)
                if nxt.is_terminal() or nxt.current_player() == root_player:
                    non_losing.append(act)
                    continue
                opp = nxt.current_player()
                opp_wins = False
                for opp_act in nxt.order_actions(nxt.legal_actions()):
                    if time.perf_counter() >= deadline:
                        break
                    after = nxt.apply_action(opp_act)
                    if after.is_terminal() and after.winner() == opp:
                        opp_wins = True
                        break
                if not opp_wins:
                    non_losing.append(act)
            if non_losing:
                root.untried_actions = non_losing
                if len(root.untried_actions) == 1:
                    self._record_search(started, iterations)
                    return root.untried_actions[0]

        while time.perf_counter() < deadline:
            iterations += 1
            node = root
            tree_moves: list[tuple[_MCTSNode, int, Any]] = []

            # 1. Selection with Progressive Widening + RAVE
            while node.children and (
                not node.untried_actions
                or len(node.children) >= self._max_children(node.visits)
            ):
                node = node.ucb1_select(self.exploration, self.rave_equiv)
                if node.player_who_moved is not None:
                    tree_moves.append((node, node.player_who_moved, node.action))

            # 2. Expansion (respecting Progressive Widening cap)
            if node.untried_actions and len(node.children) < self._max_children(node.visits):
                act = node.untried_actions.pop()
                mover = node.state.current_player()
                nxt_state = node.state.apply_action(act)
                child = _MCTSNode(
                    state=nxt_state,
                    parent=node,
                    action=act,
                    player_who_moved=mover,
                )
                node.children.append(child)
                node = child
                tree_moves.append((node, mover, act))

            # 3. Tactical Rollout with trace for AMAF/RAVE
            winner, rollout_moves = self._simulate_with_trace(
                node.state, root_player, deadline
            )

            # 4. Backpropagation + AMAF/RAVE update
            # Collect all (mover, action) pairs played from the leaf onward
            all_played: list[tuple[int, Any]] = [
                (m, a) for (_, m, a) in tree_moves
            ] + rollout_moves

            cur: Optional[_MCTSNode] = node
            # Track moves played at or below `cur`
            while cur is not None:
                cur.visits += 1
                if cur.player_who_moved is not None:
                    if winner == cur.player_who_moved:
                        cur.wins += 1.0
                    elif winner == 0 or winner is None:
                        cur.wins += 0.5

                # Update AMAF statistics for actions played by cur's side-to-move
                if cur.children:
                    side_to_move = cur.state.current_player()
                    reward = (
                        1.0
                        if winner == side_to_move
                        else (0.5 if (winner == 0 or winner is None) else 0.0)
                    )
                    seen_acts: set[Any] = set()
                    for m, a in all_played:
                        if m == side_to_move and a not in seen_acts:
                            seen_acts.add(a)
                            cur.amaf_visits[a] = cur.amaf_visits.get(a, 0) + 1
                            cur.amaf_wins[a] = cur.amaf_wins.get(a, 0.0) + reward

                cur = cur.parent

        if not root.children:
            self._record_search(started, iterations)
            return actions[0]

        # Select most visited child (with gentle ExperienceMemory tie-breaker)
        best_child = max(
            root.children,
            key=lambda c: c.visits + self.memory.get_bias(root_key, c.action) * 0.01,
        )
        self._record_search(started, iterations)
        return best_child.action

    def _simulate(
        self,
        state: GameState,
        root_player: int,
        deadline: float = math.inf,
    ) -> Optional[int]:
        winner, _ = self._simulate_with_trace(state, root_player, deadline)
        return winner

    def _simulate_with_trace(
        self,
        state: GameState,
        root_player: int,
        deadline: float = math.inf,
    ) -> tuple[Optional[int], list[tuple[int, Any]]]:
        cur = state
        steps = 0
        trace: list[tuple[int, Any]] = []

        while not cur.is_terminal() and steps < self.rollout_depth:
            if time.perf_counter() >= deadline:
                break
            legal = cur.legal_actions()
            if not legal:
                break

            mover = cur.current_player()
            if steps == 0:
                candidates = cur.order_actions(legal)[:4]
            elif len(legal) <= 4:
                candidates = legal
            else:
                candidates = self._rng.sample(legal, 4)

            # 1. Immediate 1-ply win check
            chosen_action = None
            for action in candidates:
                if time.perf_counter() >= deadline:
                    break
                nxt = cur.apply_action(action)
                if nxt.is_terminal() and nxt.winner() == mover:
                    chosen_action = action
                    break

            if time.perf_counter() >= deadline:
                break

            # 2. 1-ply opponent-win blocking on early rollout steps
            if chosen_action is None and steps < 2 and len(candidates) > 1:
                probe_nxt = cur.apply_action(candidates[-1])
                if not probe_nxt.is_terminal() and probe_nxt.current_player() != mover:
                    opp = probe_nxt.current_player()
                    for opp_act in probe_nxt.order_actions(probe_nxt.legal_actions())[:4]:
                        after = probe_nxt.apply_action(opp_act)
                        if after.is_terminal() and after.winner() == opp:
                            if opp_act in legal:
                                chosen_action = opp_act
                            break

            # 3. Heuristic-weighted selection vs random exploration
            if chosen_action is None:
                if (
                    steps == 0
                    and len(candidates) > 1
                    and hasattr(self._rng, "random")
                    and self._rng.random() < 0.7
                ):
                    chosen_action = max(
                        candidates[:3],
                        key=lambda a: cur.apply_action(a).evaluate(mover),
                    )
                else:
                    chosen_action = self._rng.choice(candidates)

            cur = cur.apply_action(chosen_action)
            trace.append((mover, chosen_action))
            steps += 1

        if cur.is_terminal():
            return cur.winner(), trace

        # Heuristic cutoff if rollout depth reached
        score = cur.evaluate(root_player)
        if score > 0:
            return root_player, trace
        if score < 0:
            return -root_player, trace
        return 0, trace

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
