"""Fast exact late-game simultaneous solver for Isolation Arena using 81-bit bitboards."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    BOMB_COUNTDOWNS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    Action,
    IsolationArenaState,
)
from agentwars.games.isolation_eval import flood_fill_component


class _ExactTimeout(Exception):
    """Raised when the exact solver exhausts its node or time budget."""


@dataclass(frozen=True, slots=True)
class ExactResult:
    """Proven exact outcome (+1 WIN, 0 DRAW, -1 LOSS) and distance-to-result."""

    outcome: int
    distance: int
    best_action: Optional[Action]
    nodes: int
    disconnected: bool = False


def _rank_key(outcome: int, distance: int) -> tuple[int, int]:
    """Compare (outcome, distance): prefer fastest proven win and longest proven loss."""
    if outcome == 1:
        return (1, -distance)
    if outcome == -1:
        return (-1, distance)
    return (0, distance)


def _longest_path_moves(
    start: int,
    component: int,
    deadline: float,
    budget_state: list[int],
    max_nodes: int,
    cache: dict[tuple[int, int, int], int],
) -> int:
    """Return exact maximum number of moves (edges) from `start` inside `component`."""
    nmasks = NEIGHBOR_MASKS

    def visit(pos: int, visited: int) -> int:
        budget_state[0] += 1
        if (budget_state[0] & 127) == 0:
            if budget_state[0] >= max_nodes or time.perf_counter() >= deadline:
                raise _ExactTimeout()
        key = (component, pos, visited)
        cached = cache.get(key)
        if cached is not None:
            return cached

        moves = nmasks[pos] & component & ~visited
        if not moves:
            return 0

        ordered: list[tuple[int, int]] = []
        while moves:
            bit = moves & -moves
            nxt = bit.bit_length() - 1
            moves ^= bit
            deg = (nmasks[nxt] & component & ~visited).bit_count()
            ordered.append((deg, nxt))
        ordered.sort()

        best = 0
        rem_cap = component.bit_count() - visited.bit_count()
        for _, nxt in ordered:
            val = 1 + visit(nxt, visited | (1 << nxt))
            if val > best:
                best = val
                if best >= rem_cap:
                    break
        cache[key] = best
        return best

    return visit(start, 1 << start)


def _solve_disconnected(
    state: IsolationArenaState,
    my_player: int,
    deadline: float,
    max_nodes: int,
) -> Optional[ExactResult]:
    """Exact survival-length comparison when players are permanently separated with no bombs."""
    if state.bomb_owner != 0 or state.bomb_pickup_active or state.placed_bomb_cell >= 0:
        return None

    my_pos = state.pos_a if my_player == 1 else state.pos_b
    opp_pos = state.pos_b if my_player == 1 else state.pos_a
    open_mask = ALL_CELLS_MASK & ~(state.obstacles | state.trails)
    my_bit = 1 << my_pos
    opp_bit = 1 << opp_pos

    my_comp = flood_fill_component(my_bit, (open_mask & ~opp_bit) | my_bit)
    opp_comp = flood_fill_component(opp_bit, (open_mask & ~my_bit) | opp_bit)

    # Must be permanently separated (cannot share or touch each other's component)
    if (my_comp & opp_comp) or ((NEIGHBOR_MASKS[my_pos] & opp_comp) != 0):
        return None
    if my_comp.bit_count() > 24 or opp_comp.bit_count() > 24:
        return None

    budget_state = [0]
    cache: dict[tuple[int, int, int], int] = {}
    opp_moves = _longest_path_moves(opp_pos, opp_comp, deadline, budget_state, max_nodes, cache)

    # Evaluate each legal first move for `my_player` to pick fastest win / longest loss
    my_first_mask = NEIGHBOR_MASKS[my_pos] & my_comp & ~my_bit
    if not my_first_mask:
        outcome = 0 if opp_moves == 0 else -1
        return ExactResult(outcome=outcome, distance=1, best_action=None, nodes=budget_state[0], disconnected=True)

    best_act: Optional[Action] = None
    best_rank = (-2, -999999)
    best_outcome = -1
    best_dist = 1

    m = my_first_mask
    comp_after = my_comp & ~my_bit
    while m:
        bit = m & -m
        nxt = bit.bit_length() - 1
        m ^= bit
        sub_comp = flood_fill_component(1 << nxt, comp_after)
        my_moves = 1 + _longest_path_moves(nxt, sub_comp, deadline, budget_state, max_nodes, cache)
        if my_moves > opp_moves:
            out, dist = 1, opp_moves + 1
        elif my_moves < opp_moves:
            out, dist = -1, my_moves + 1
        else:
            out, dist = 0, my_moves + 1
        rk = _rank_key(out, dist)
        if rk > best_rank:
            best_rank = rk
            best_outcome = out
            best_dist = dist
            best_act = ("move", nxt)

    return ExactResult(
        outcome=best_outcome,
        distance=best_dist,
        best_action=best_act,
        nodes=budget_state[0],
        disconnected=True,
    )


def solve_exact_endgame(
    state: IsolationArenaState,
    my_player: int,
    time_budget: float = 0.50,
    max_nodes: int = 35_000,
) -> Optional[ExactResult]:
    """Solve late-game Isolation Arena state exactly within `time_budget` and `max_nodes`.

    Returns `ExactResult` if gated and solved to a proven WIN/DRAW/LOSS, else `None`.
    """
    if state._winner is not None:
        out = 1 if state._winner == my_player else (-1 if state._winner == -my_player else 0)
        return ExactResult(outcome=out, distance=0, best_action=None, nodes=1)

    # Cannot prove exact outcome if an opponent bomb has an unknown secret countdown
    if state.placed_bomb_cell >= 0 and state.placed_bomb_blast_turn < 0:
        return None

    start_t = time.perf_counter()
    deadline = start_t + max(0.005, time_budget)

    # 1. Disconnected component exact survival-length check
    try:
        disc = _solve_disconnected(state, my_player, deadline, max_nodes)
        if disc is not None:
            return disc
    except _ExactTimeout:
        return None

    # 2. Cheap gating checks for simultaneous exact search
    my_pos = state.pos_a if my_player == 1 else state.pos_b
    opp_pos = state.pos_b if my_player == 1 else state.pos_a
    pb_mask = (1 << state.placed_bomb_cell) if state.placed_bomb_cell >= 0 else 0
    open_mask = ALL_CELLS_MASK & ~(state.obstacles | state.trails | pb_mask)

    my_deg = (NEIGHBOR_MASKS[my_pos] & open_mask & ~(1 << opp_pos)).bit_count()
    opp_deg = (NEIGHBOR_MASKS[opp_pos] & open_mask & ~(1 << my_pos)).bit_count()
    branch_sum = my_deg + opp_deg

    comp = flood_fill_component((1 << my_pos) | (1 << opp_pos), open_mask | (1 << my_pos) | (1 << opp_pos), max_steps=22)
    reach_cells = comp.bit_count()

    if reach_cells > 20 and branch_sum > 6:
        return None

    # 3. Exact simultaneous minimax with memoization
    nmasks = NEIGHBOR_MASKS
    memo: dict[tuple[int, int, int, int, bool, int, int, int], tuple[int, int]] = {}
    nodes = 0

    def legal_list(pos: int, other: int, trails: int, pb_cell: int, b_owner: int, p_id: int) -> list[Action]:
        blocked = state.obstacles | trails | (1 << other) | ((1 << pb_cell) if pb_cell >= 0 else 0)
        mask = nmasks[pos] & ~blocked
        acts: list[Action] = []
        while mask:
            bit = mask & -mask
            acts.append(("move", bit.bit_length() - 1))
            mask ^= bit
        if b_owner == p_id and pb_cell < 0:
            for cd in BOMB_COUNTDOWNS:
                acts.append(("bomb", cd))
        return acts

    def solve(
        pos_a: int,
        pos_b: int,
        trails: int,
        b_owner: int,
        pickup: bool,
        pb_cell: int,
        pb_owner: int,
        pb_blast: int,
        turn: int,
    ) -> tuple[int, int, Optional[Action]]:
        nonlocal nodes
        nodes += 1
        if (nodes & 127) == 0:
            if nodes >= max_nodes or time.perf_counter() >= deadline:
                raise _ExactTimeout()

        # Start-of-turn trapped-player check
        pb_m = (1 << pb_cell) if pb_cell >= 0 else 0
        can_a = (nmasks[pos_a] & ~(state.obstacles | trails | (1 << pos_b) | pb_m)) != 0
        can_b = (nmasks[pos_b] & ~(state.obstacles | trails | (1 << pos_a) | pb_m)) != 0
        if not can_a and not can_b:
            return 0, 0, None
        if not can_a:
            return (-1 if my_player == 1 else 1), 0, None
        if not can_b:
            return (1 if my_player == 1 else -1), 0, None

        rem_blast = (pb_blast - turn) if pb_cell >= 0 else -1
        mkey = (pos_a, pos_b, trails, b_owner, pickup, pb_cell, pb_owner, rem_blast)
        cached = memo.get(mkey)
        if cached is not None:
            return cached[0], cached[1], None

        my_p = pos_a if my_player == 1 else pos_b
        opp_p = pos_b if my_player == 1 else pos_a
        my_acts = legal_list(my_p, opp_p, trails, pb_cell, b_owner, my_player)
        opp_acts = legal_list(opp_p, my_p, trails, pb_cell, b_owner, -my_player)

        best_out = -1
        best_dist = 0
        best_rank = (-2, -999999)
        best_act: Optional[Action] = my_acts[0]

        for ma in my_acts:
            worst_rank = (2, 999999)
            worst_out = 1
            worst_dist = 0

            for oa in opp_acts:
                act_a, act_b = (ma, oa) if my_player == 1 else (oa, ma)
                ka, va = act_a
                kb, vb = act_b
                n_pa, n_pb, n_tr = pos_a, pos_b, trails
                n_bo, n_pu = b_owner, pickup
                n_pbc, n_pbo, n_pbb = pb_cell, pb_owner, pb_blast

                # Step 3: Move & simultaneous collision
                if ka == "move" and kb == "move" and va == vb:
                    n_tr |= 1 << va
                    if n_pu and va == CENTER_CELL:
                        n_pu = False
                else:
                    if ka == "move":
                        n_tr |= 1 << pos_a
                        n_pa = va
                        if n_pu and n_pa == CENTER_CELL:
                            n_pu = False
                            n_bo = 1
                    if kb == "move":
                        n_tr |= 1 << pos_b
                        n_pb = vb
                        if n_pu and n_pb == CENTER_CELL:
                            n_pu = False
                            n_bo = -1

                # Step 4: Place
                if ka == "bomb":
                    n_bo = 0
                    n_pbc = n_pa
                    n_pbo = 1
                    n_pbb = turn + va
                if kb == "bomb":
                    n_bo = 0
                    n_pbc = n_pb
                    n_pbo = -1
                    n_pbb = turn + vb

                # Step 5: Post-movement blast
                if n_pbc >= 0 and n_pbb >= 0 and turn == n_pbb:
                    bmask = BLAST_MASKS[n_pbc]
                    n_tr &= ~bmask
                    a_hit = bool(bmask & (1 << n_pa))
                    b_hit = bool(bmask & (1 << n_pb))
                    n_pbc, n_pbo, n_pbb = -1, 0, -1
                    if a_hit and b_hit:
                        c_out, c_dist = 0, 1
                    elif a_hit:
                        c_out, c_dist = (-1 if my_player == 1 else 1), 1
                    elif b_hit:
                        c_out, c_dist = (1 if my_player == 1 else -1), 1
                    else:
                        sub_out, sub_dist, _ = solve(
                            n_pa, n_pb, n_tr, n_bo, n_pu, n_pbc, n_pbo, n_pbb, turn + 1
                        )
                        c_out, c_dist = sub_out, sub_dist + 1
                else:
                    sub_out, sub_dist, _ = solve(
                        n_pa, n_pb, n_tr, n_bo, n_pu, n_pbc, n_pbo, n_pbb, turn + 1
                    )
                    c_out, c_dist = sub_out, sub_dist + 1

                c_rk = _rank_key(c_out, c_dist)
                if c_rk < worst_rank:
                    worst_rank = c_rk
                    worst_out = c_out
                    worst_dist = c_dist

            if worst_rank > best_rank:
                best_rank = worst_rank
                best_out = worst_out
                best_dist = worst_dist
                best_act = ma

        memo[mkey] = (best_out, best_dist)
        return best_out, best_dist, best_act

    try:
        out, dist, act = solve(
            state.pos_a,
            state.pos_b,
            state.trails,
            state.bomb_owner,
            state.bomb_pickup_active,
            state.placed_bomb_cell,
            state.placed_bomb_owner,
            state.placed_bomb_blast_turn,
            state.turn,
        )
        return ExactResult(outcome=out, distance=dist, best_action=act, nodes=nodes, disconnected=False)
    except _ExactTimeout:
        return None
