"""Zero-allocation tactical threat-pattern & fork-geometry evaluator for LiveGameState."""

from __future__ import annotations

from threading import local
from typing import Sequence

# Per-thread generation-stamped scratch buffers keep fork counting allocation
# free after warmup without allowing concurrent searches to corrupt one another.
_SCRATCH = local()
_END_MASKS_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}


def _get_window_end_pairs(
    rows: int,
    cols: int,
    win_k: int,
    windows: Sequence[Sequence[int]],
    window_masks: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    key = (rows, cols, win_k)
    cached = _END_MASKS_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    last = win_k - 1
    pairs = tuple(
        (wm, (1 << w[0]) | (1 << w[last]))
        for wm, w in zip(window_masks, windows)
    )
    _END_MASKS_CACHE[key] = pairs  # type: ignore[assignment]
    return pairs


class _ScratchBuffers:
    __slots__ = ("capacity", "stamp", "own_hits", "opp_hits", "generation")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.stamp = [0] * capacity
        self.own_hits = [0] * capacity
        self.opp_hits = [0] * capacity
        self.generation = 0


def evaluate_live_board(
    board: Sequence[int],
    rows: int,
    cols: int,
    win_k: int,
    player: int,
    windows: Sequence[Sequence[int]],
    own_bits: int = -1,
    opp_bits: int = -1,
    window_masks: Sequence[int] | None = None,
) -> float:
    """Evaluate a grid board from ``player``'s perspective in O(len(windows) * win_k).

    Features:
    - Open-ended threats (``_XX_``) scored substantially higher than half-blocked
      threats (``OXX_`` / edge-adjacent).
    - Split threats (``XX_X`` / ``X_XX``) detected and rewarded.
    - Multi-window fork intersections tracked via generation-stamped scratch buffers
      with zero heap allocations per call.
    - Active-player tempo bonus.
    """
    n = rows * cols
    scratch = getattr(_SCRATCH, "buffers", None)
    if scratch is None or n > scratch.capacity:
        capacity = max(512, n)
        scratch = _ScratchBuffers(capacity)
        _SCRATCH.buffers = scratch

    capacity = scratch.capacity
    stamp = scratch.stamp
    own_hits = scratch.own_hits
    opp_hits = scratch.opp_hits
    gen = scratch.generation + 1
    if gen >= 1_000_000_000:
        stamp[:] = [0] * capacity
        gen = 1
    scratch.generation = gen

    opp = -player
    k = win_k
    k_minus_1 = k - 1
    k_minus_2 = k - 2

    score = 12.0  # Tempo bonus for `player` (side to move)
    own_threats = 0
    opp_threats = 0
    own_forks = 0
    opp_forks = 0

    # Fast center-column bias
    center_col = cols >> 1
    for r in range(rows):
        c_cell = board[r * cols + center_col]
        if c_cell == player:
            score += 3.5
        elif c_cell == opp:
            score -= 3.5

    if window_masks is not None and own_bits >= 0 and opp_bits >= 0:
        occ_bits = own_bits | opp_bits
        pairs = _get_window_end_pairs(rows, cols, k, windows, window_masks)
        for w_mask, end_mask in pairs:
            mine = (w_mask & own_bits).bit_count()
            theirs = (w_mask & opp_bits).bit_count()
            if theirs == 0:
                if mine == 0:
                    continue
                if mine == k:
                    return 1_000_000.0
                if mine == k_minus_1:
                    own_threats += 1
                    empty_bit = w_mask & ~own_bits
                    e1 = empty_bit.bit_length() - 1
                    score += 145.0 if (empty_bit & end_mask) == 0 else 115.0
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 1
                        opp_hits[e1] = 0
                    else:
                        own_hits[e1] += 1
                        if own_hits[e1] == 2:
                            own_forks += 1
                elif mine == k_minus_2 and k_minus_2 >= 1:
                    score += 48.0 if (occ_bits & end_mask) == 0 else 16.0
                    if k_minus_2 >= 2:
                        empty_bits = w_mask & ~own_bits
                        lsb = empty_bits & -empty_bits
                        e1 = lsb.bit_length() - 1
                        e2 = (empty_bits ^ lsb).bit_length() - 1
                        if stamp[e1] != gen:
                            stamp[e1] = gen
                            own_hits[e1] = 1
                            opp_hits[e1] = 0
                        else:
                            own_hits[e1] += 1
                            if own_hits[e1] == 2:
                                own_forks += 1
                        if stamp[e2] != gen:
                            stamp[e2] = gen
                            own_hits[e2] = 1
                            opp_hits[e2] = 0
                        else:
                            own_hits[e2] += 1
                            if own_hits[e2] == 2:
                                own_forks += 1
                else:
                    score += 2.5 * mine
            elif mine == 0:
                if theirs == k:
                    return -1_000_000.0
                if theirs == k_minus_1:
                    opp_threats += 1
                    empty_bit = w_mask & ~opp_bits
                    e1 = empty_bit.bit_length() - 1
                    score -= 175.0 if (empty_bit & end_mask) == 0 else 140.0
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 0
                        opp_hits[e1] = 1
                    else:
                        opp_hits[e1] += 1
                        if opp_hits[e1] == 2:
                            opp_forks += 1
                elif theirs == k_minus_2 and k_minus_2 >= 1:
                    score -= 58.0 if (occ_bits & end_mask) == 0 else 19.5
                    if k_minus_2 >= 2:
                        empty_bits = w_mask & ~opp_bits
                        lsb = empty_bits & -empty_bits
                        e1 = lsb.bit_length() - 1
                        e2 = (empty_bits ^ lsb).bit_length() - 1
                        if stamp[e1] != gen:
                            stamp[e1] = gen
                            own_hits[e1] = 0
                            opp_hits[e1] = 1
                        else:
                            opp_hits[e1] += 1
                            if opp_hits[e1] == 2:
                                opp_forks += 1
                        if stamp[e2] != gen:
                            stamp[e2] = gen
                            own_hits[e2] = 0
                            opp_hits[e2] = 1
                        else:
                            opp_hits[e2] += 1
                            if opp_hits[e2] == 2:
                                opp_forks += 1
                else:
                    score -= 3.0 * theirs
    else:
        for win in windows:
            mine = 0
            theirs = 0
            e1 = -1
            e2 = -1
            for idx in win:
                cell = board[idx]
                if cell == player:
                    mine += 1
                elif cell == opp:
                    theirs += 1
                else:
                    if e1 == -1:
                        e1 = idx
                    else:
                        e2 = idx

            if theirs == 0:
                if mine == 0:
                    continue
                if mine == k:
                    return 1_000_000.0
                if mine == k_minus_1:
                    own_threats += 1
                    # Split threat (e.g. XX_X) when the single gap is interior
                    if e1 != win[0] and e1 != win[k_minus_1]:
                        score += 145.0
                    else:
                        score += 115.0
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 1
                        opp_hits[e1] = 0
                    else:
                        own_hits[e1] += 1
                        if own_hits[e1] == 2:
                            own_forks += 1
                elif mine == k_minus_2 and k_minus_2 >= 1:
                    # Open-ended (_XX_) vs half-blocked/edge (XX__)
                    if board[win[0]] == 0 and board[win[k_minus_1]] == 0:
                        score += 48.0
                    else:
                        score += 16.0
                    if e1 != -1:
                        if stamp[e1] != gen:
                            stamp[e1] = gen
                            own_hits[e1] = 1
                            opp_hits[e1] = 0
                        else:
                            own_hits[e1] += 1
                            if own_hits[e1] == 2:
                                own_forks += 1
                    if e2 != -1:
                        if stamp[e2] != gen:
                            stamp[e2] = gen
                            own_hits[e2] = 1
                            opp_hits[e2] = 0
                        else:
                            own_hits[e2] += 1
                            if own_hits[e2] == 2:
                                own_forks += 1
                else:
                    score += 2.5 * mine
            elif mine == 0:
                if theirs == k:
                    return -1_000_000.0
                if theirs == k_minus_1:
                    opp_threats += 1
                    if e1 != win[0] and e1 != win[k_minus_1]:
                        score -= 175.0
                    else:
                        score -= 140.0
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 0
                        opp_hits[e1] = 1
                    else:
                        opp_hits[e1] += 1
                        if opp_hits[e1] == 2:
                            opp_forks += 1
                elif theirs == k_minus_2 and k_minus_2 >= 1:
                    if board[win[0]] == 0 and board[win[k_minus_1]] == 0:
                        score -= 58.0
                    else:
                        score -= 19.5
                    if e1 != -1:
                        if stamp[e1] != gen:
                            stamp[e1] = gen
                            own_hits[e1] = 0
                            opp_hits[e1] = 1
                        else:
                            opp_hits[e1] += 1
                            if opp_hits[e1] == 2:
                                opp_forks += 1
                    if e2 != -1:
                        if stamp[e2] != gen:
                            stamp[e2] = gen
                            own_hits[e2] = 0
                            opp_hits[e2] = 1
                        else:
                            opp_hits[e2] += 1
                            if opp_hits[e2] == 2:
                                opp_forks += 1
                else:
                    score -= 3.0 * theirs

    if own_threats:
        # Active player with an immediate threat has decisive tempo
        score += 260.0 * own_threats
    if opp_threats >= 2:
        # Double threat against us is nearly fatal
        score -= 420.0 * opp_threats
    elif opp_threats == 1:
        score -= 150.0

    if own_forks:
        score += 85.0 * own_forks
    if opp_forks:
        score -= 100.0 * opp_forks

    return score
