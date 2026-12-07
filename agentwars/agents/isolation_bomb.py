"""Bomb tactics module for Isolation Arena: pickup, offensive trap, defensive escape."""

from __future__ import annotations

import random
from typing import Optional

from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    BOMB_COUNTDOWNS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    IsolationArenaState,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import flood_fill_area


def _has_exact_escape_path(
    pos: int,
    step: int,
    countdown: int,
    visited: int,
    base_passable: int,
    blast: int,
    obstacles: int,
    trails: int,
    opp_pos: int,
) -> bool:
    """Exact DFS checking if a legal `countdown`-step path ends outside `blast` with deg >= 1."""
    if step == countdown:
        if blast & (1 << pos):
            return False
        trails_after = (trails | visited) & ~blast
        passable_after = ALL_CELLS_MASK & ~(obstacles | trails_after | (1 << pos))
        return (NEIGHBOR_MASKS[pos] & passable_after) != 0

    nxt_mask = NEIGHBOR_MASKS[pos] & base_passable & ~visited
    if step == 0 and 0 <= opp_pos < 81:
        nxt_mask &= ~(1 << opp_pos)
    if not nxt_mask:
        return False

    # Explore cells outside blast first for fast early exit
    outside = nxt_mask & ~blast
    inside = nxt_mask & blast
    for group in (outside, inside):
        m = group
        while m:
            lsb = m & -m
            nxt_pos = lsb.bit_length() - 1
            if _has_exact_escape_path(
                nxt_pos,
                step + 1,
                countdown,
                visited | lsb,
                base_passable,
                blast,
                obstacles,
                trails,
                opp_pos,
            ):
                return True
            m ^= lsb
    return False


def can_escape_own_bomb(
    my_pos: int,
    obstacles: int,
    trails: int,
    opp_pos: int,
    countdown: int,
) -> bool:
    """Verify at least one exact `countdown`-step path ends outside BLAST_MASKS[my_pos] with deg >= 1."""
    if countdown < 1:
        return False
    blast = BLAST_MASKS[my_pos]
    base_passable = ALL_CELLS_MASK & ~(obstacles | trails | (1 << my_pos))
    return _has_exact_escape_path(
        pos=my_pos,
        step=0,
        countdown=countdown,
        visited=1 << my_pos,
        base_passable=base_passable,
        blast=blast,
        obstacles=obstacles,
        trails=trails,
        opp_pos=opp_pos,
    )


def _count_opp_safe_paths(
    pos: int,
    step: int,
    max_steps: int,
    visited: int,
    base_passable: int,
    blast: int,
    obstacles: int,
    trails: int,
) -> tuple[int, int]:
    """Return (safe_paths, multi_exit_safe_paths) for opponent over `max_steps` moves."""
    if step == max_steps:
        if blast & (1 << pos):
            return 0, 0
        trails_after = (trails | visited) & ~blast
        passable_after = ALL_CELLS_MASK & ~(obstacles | trails_after | (1 << pos))
        deg = (NEIGHBOR_MASKS[pos] & passable_after).bit_count()
        if deg >= 2:
            return 1, 1
        return (1, 0) if deg >= 1 else (0, 0)

    nxt_mask = NEIGHBOR_MASKS[pos] & base_passable & ~visited
    if not nxt_mask:
        return 0, 0

    safe_total = 0
    multi_total = 0
    m = nxt_mask
    while m:
        lsb = m & -m
        nxt_pos = lsb.bit_length() - 1
        s_cnt, m_cnt = _count_opp_safe_paths(
            nxt_pos,
            step + 1,
            max_steps,
            visited | lsb,
            base_passable,
            blast,
            obstacles,
            trails,
        )
        safe_total += s_cnt
        multi_total += m_cnt
        if multi_total > 0:
            # Early exit once opponent has at least one multi-exit safe path
            return safe_total, multi_total
        m ^= lsb
    return safe_total, multi_total


def _has_simple_path(
    pos: int,
    steps_left: int,
    visited: int,
    passable: int,
    blast: int,
    require_mobility: bool,
) -> bool:
    """Find a legal no-revisit path ending outside ``blast``.

    A mover leaves a trail on every vacated cell, so revisiting is never legal.
    The small maximum bomb horizon (five turns) makes this exact DFS cheaper and
    more faithful than a reachability/BFS approximation.
    """
    if steps_left == 0:
        if blast & (1 << pos):
            return False
        if not require_mobility:
            return True
        # At the next Start phase the current square is occupied and every
        # visited square is a trail (apart from blast-cleared trails).
        future_trails = (visited & ~(1 << pos)) & ~blast
        future_passable = passable & ~future_trails & ~(1 << pos)
        return bool(NEIGHBOR_MASKS[pos] & future_passable)

    moves = NEIGHBOR_MASKS[pos] & passable & ~visited
    # Trying exterior cells first gives tactical callers an early answer.
    for candidates in (moves & ~blast, moves & blast):
        remaining = candidates
        while remaining:
            bit = remaining & -remaining
            if _has_simple_path(
                bit.bit_length() - 1,
                steps_left - 1,
                visited | bit,
                passable,
                blast,
                require_mobility,
            ):
                return True
            remaining ^= bit
    return False


def _opponent_is_guaranteed_blast_hit(
    opp_pos: int,
    moves_before_blast: int,
    passable: int,
    blast: int,
) -> bool:
    """True iff *every* legal simple opponent path ends in the blast area."""
    return not _has_simple_path(
        opp_pos,
        moves_before_blast,
        1 << opp_pos,
        passable,
        blast,
        require_mobility=False,
    )


def counter_bomb_safe_moves(state: IsolationArenaState, my_player: int) -> int:
    """Return first moves safe against every unknown enemy countdown.

    A placed enemy bomb may detonate as early as ``placed_turn + 2``.  The
    returned bitmask contains only moves for which an exact simple continuation
    reaches outside the blast by that earliest blast, with a legal next move
    after blast-cleared trails are applied.  This is intentionally conservative:
    safety against the earliest detonation is the only guarantee available when
    the owner keeps the countdown secret.
    """
    cell = state.placed_bomb_cell
    placed_turn = state.placed_bomb_placed_turn
    if cell < 0 or placed_turn < 0:
        return 0

    my_pos = state.pos_a if my_player == 1 else state.pos_b
    opp_pos = state.pos_b if my_player == 1 else state.pos_a
    blast = BLAST_MASKS[cell]
    # State is observed at Start of ``state.turn``.  Both the current turn and
    # the explosion turn include movement before the blast.
    moves_left = max(1, placed_turn + 2 - state.turn + 1)
    moves_left = min(moves_left, 3)  # stale observations need no deep search
    blocked = state.obstacles | state.trails | (1 << opp_pos) | (1 << cell)
    passable = ALL_CELLS_MASK & ~blocked
    first_moves = NEIGHBOR_MASKS[my_pos] & passable
    safe = 0
    remaining = first_moves
    while remaining:
        bit = remaining & -remaining
        target = bit.bit_length() - 1
        if _has_simple_path(
            target,
            moves_left - 1,
            (1 << my_pos) | bit,
            passable,
            blast,
            require_mobility=True,
        ):
            safe |= bit
        remaining ^= bit
    return safe


def evaluate_bomb_placement(
    state: IsolationArenaState,
    player: int,
    countdown: int,
) -> float:
    """Score placing the bomb at `my_pos` with `countdown` in {2, 3, 4, 5}."""
    my_pos = state.pos_a if player == 1 else state.pos_b
    opp_pos = state.pos_b if player == 1 else state.pos_a

    if not can_escape_own_bomb(my_pos, state.obstacles, state.trails, opp_pos, countdown):
        return -500_000.0

    blast = BLAST_MASKS[my_pos]
    passable_now = ALL_CELLS_MASK & ~(state.obstacles | state.trails)
    passable_with_bomb = passable_now & ~(1 << my_pos)

    # 1. Forced trap detection.  The opponent gets a simultaneous move on the
    # placement turn plus ``countdown`` later moves.  Verify every simple path,
    # rather than mistaking BFS reachability for a guaranteed escape.
    if _opponent_is_guaranteed_blast_hit(
        opp_pos, countdown + 1, passable_with_bomb, blast
    ):
        return 400_000.0

    opp_safe_paths, opp_multi_paths = _count_opp_safe_paths(
        pos=opp_pos, step=0, max_steps=countdown + 1,
        visited=1 << opp_pos, base_passable=passable_with_bomb,
        blast=blast, obstacles=state.obstacles, trails=state.trails,
    )

    opp_area_before = flood_fill_area(1 << opp_pos, passable_now)
    opp_area_with_bomb = flood_fill_area(1 << opp_pos, passable_with_bomb)
    if opp_multi_paths == 0 and opp_area_with_bomb <= 12:
        return 400_000.0

    area_now = flood_fill_area(1 << my_pos, passable_now)
    passable_after = passable_now | (blast & ~state.obstacles)
    area_after = flood_fill_area(1 << my_pos, passable_after)

    score = -25.0  # Base opportunity cost of spending the one-time bomb & losing a tempo move

    # 2. Strategic wall-break escape (defensive bombing)
    if (area_now <= 14 or area_now < opp_area_before - 6) and area_after >= area_now + 6:
        score += 120.0 + (area_after - area_now) * 8.0
        if area_now <= 6:
            # Urgent escape: strongly prefer countdown=2
            score += 35.0 if countdown == 2 else (20.0 if countdown == 3 else 5.0)
        else:
            # Prefer countdown=2 or countdown=3 (2 moves to align with newly blasted gap on T+3)
            if countdown == 3:
                score += 28.0
            elif countdown == 2:
                score += 24.0
            elif countdown == 4:
                score += 10.0

    # 3. 2-turn squeeze traps & partition cuts (avoid burning bomb on wide-open board)
    opp_dist = chebyshev_dist(my_pos, opp_pos)
    if opp_dist <= 2:
        opp_mob = (NEIGHBOR_MASKS[opp_pos] & passable_with_bomb).bit_count()
        safe_first_exits = 0
        m_ex = NEIGHBOR_MASKS[my_pos] & passable_now & ~(1 << opp_pos)
        while m_ex:
            lsb = m_ex & -m_ex
            m_ex ^= lsb
            cand_c = lsb.bit_length() - 1
            if _has_exact_escape_path(
                pos=cand_c,
                step=1,
                countdown=countdown,
                visited=(1 << my_pos) | lsb,
                base_passable=passable_now,
                blast=blast,
                obstacles=state.obstacles,
                trails=state.trails,
                opp_pos=opp_pos,
            ):
                safe_first_exits += 1
        if opp_area_with_bomb < opp_area_before and area_after > opp_area_with_bomb + 4 and safe_first_exits >= 2:
            score += 140.0 + (opp_area_before - opp_area_with_bomb) * 6.0
            if countdown == 2:
                score += 25.0
        elif opp_dist <= 1 and (opp_mob <= 3 or opp_area_with_bomb <= 18) and safe_first_exits >= 2:
            score += 65.0
            if countdown == 2:
                score += 20.0
        elif opp_mob <= 2 and safe_first_exits >= 2:
            score += 45.0

    return score


def best_bomb_countdown(state: IsolationArenaState, player: int) -> Optional[tuple[int, float]]:
    """Return (best_countdown, score) if placing a bomb is legal, else None."""
    if state.bomb_owner != player or state.placed_bomb_cell >= 0:
        return None

    scores: list[tuple[int, float]] = []
    best_cd = 3
    best_score = -1e18
    for cd in BOMB_COUNTDOWNS:
        s = evaluate_bomb_placement(state, player, cd)
        scores.append((cd, s))
        if s > best_score:
            best_score = s
            best_cd = cd

    # Forced kill: pick the shortest countdown that achieves it
    if best_score >= 400_000.0:
        for cd, s in scores:
            if s >= 400_000.0:
                return cd, s

    # Countdown deception: when wall-breaking or denying zones, vary among near-optimal (2, 3, 4)
    if best_score > 0.0:
        deception_cands = [
            (cd, s) for cd, s in scores if cd in (2, 3, 4) and s >= best_score - 15.0
        ]
        if len(deception_cands) > 1:
            my_pos = state.pos_a if player == 1 else state.pos_b
            opp_pos = state.pos_b if player == 1 else state.pos_a
            rng = random.Random((state.turn * 131) ^ (my_pos * 17) ^ (opp_pos * 31))
            return rng.choice(deception_cands)

    return best_cd, best_score


def should_contest_bomb_pickup(state: IsolationArenaState, player: int) -> bool:
    """Return True if racing for the bomb pickup at (4,4) is favourable."""
    if not state.bomb_pickup_active:
        return False
    my_pos = state.pos_a if player == 1 else state.pos_b
    opp_pos = state.pos_b if player == 1 else state.pos_a
    my_d = chebyshev_dist(my_pos, CENTER_CELL)
    opp_d = chebyshev_dist(opp_pos, CENTER_CELL)

    if my_d > opp_d:
        return False

    passable_now = ALL_CELLS_MASK & ~(state.obstacles | state.trails)
    # Guard against blind-rushing (4,4) into a deg <= 1 self-chokepoint
    if my_d == 1:
        center_deg = (NEIGHBOR_MASKS[CENTER_CELL] & passable_now & ~(1 << my_pos)).bit_count()
        if center_deg <= 1:
            return False

    # If equidistant, contest only if collision-destroying (4,4) does not leave us trapped/disadvantaged
    if my_d == opp_d:
        if my_d == 1:
            alt_deg = (NEIGHBOR_MASKS[my_pos] & passable_now & ~(1 << CENTER_CELL)).bit_count()
            if alt_deg <= 1:
                return False
        passable_no_center = passable_now & ~(1 << CENTER_CELL)
        my_area = flood_fill_area(1 << my_pos, passable_no_center)
        opp_area = flood_fill_area(1 << opp_pos, passable_no_center)
        if my_area <= 6 or my_area < opp_area - 8:
            return False

    return True
