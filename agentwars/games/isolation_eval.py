"""Ultra-fast bitboard Voronoi, 1-cut chokepoint detection, optional C kernel, and tuned evaluator."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from agentwars.games.isolation_arena import (
    _CHEB_TABLE,
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    COLS,
    NEIGHBOR_MASKS,
    NOT_COL_0,
    NOT_COL_8,
    IsolationArenaState,
)

WIN_SCORE = 1_000_000.0

# Static interiority weights for 9x9 cells (0..80)
_CELL_CENTRALITY: tuple[float, ...] = tuple(
    (4 - max(abs(idx // 9 - 4), abs(idx % 9 - 4))) * 1.0
    for idx in range(81)
)

# Tuned evaluation weights (108-game coordinate descent across GreedyMob, Voronoi1Ply, BombRusher)
_AREA_W = 3.0
_DEG1_W = 3.5
_DEG2_W = 1.2
_CENTER_W = 0.6
_DEG1_PEN = 16.0
_OPP_DEG1_BON = 20.0
_PORTAL_PEN = 10.0
_POCKET_W = 20.0
_PICKUP_W = 6.5
_BOMB_OWN_W = 22.0
_CUT_DISCOUNT = 0.6

_VOR_CACHE_LIMIT = 16384
# Keyed by (min_pos, max_pos, pass_all) -> (vor_min, vor_max, area_min, area_max, connected, deg2_min, deg2_max, cut_min, cut_max)
_VOR_CACHE: dict[tuple[int, int, int], tuple[int, int, int, int, bool, int, int, float, float]] = {}

_FAST_EVAL_C = r"""
#include <stdint.h>

typedef struct { uint64_t lo; uint64_t hi; } bb81;

static inline bb81 bb_and(bb81 a, bb81 b) { return (bb81){a.lo & b.lo, a.hi & b.hi}; }
static inline bb81 bb_or(bb81 a, bb81 b)  { return (bb81){a.lo | b.lo, a.hi | b.hi}; }
static inline bb81 bb_not(bb81 a)         { return (bb81){~a.lo, (~a.hi) & 0x1FFFFULL}; }
static inline int  bb_nz(bb81 a)          { return (a.lo | a.hi) != 0ULL; }
static inline int  bb_eq(bb81 a, bb81 b)  { return a.lo == b.lo && a.hi == b.hi; }
static inline int  bb_pop(bb81 a)         { return __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi); }

static inline bb81 bb_shl(bb81 a, int s) {
    if (s == 0) return a;
    if (s >= 64) return (bb81){0ULL, (a.lo << (s - 64)) & 0x1FFFFULL};
    return (bb81){a.lo << s, ((a.hi << s) | (a.lo >> (64 - s))) & 0x1FFFFULL};
}

static inline bb81 bb_shr(bb81 a, int s) {
    if (s == 0) return a;
    if (s >= 64) return (bb81){a.hi >> (s - 64), 0ULL};
    return (bb81){(a.lo >> s) | (a.hi << (64 - s)), a.hi >> s};
}

static inline bb81 bb_dilate(bb81 f, bb81 nc0, bb81 nc8) {
    bb81 l = bb_shr(bb_and(f, nc0), 1);
    bb81 r = bb_shl(bb_and(f, nc8), 1);
    bb81 h = bb_or(f, bb_or(l, r));
    bb81 u = bb_shr(h, 9);
    bb81 d = bb_shl(h, 9);
    return bb_or(h, bb_or(u, d));
}

void c_flood_fill(
    uint64_t s_lo, uint64_t s_hi,
    uint64_t p_lo, uint64_t p_hi,
    uint64_t nc0_lo, uint64_t nc0_hi,
    uint64_t nc8_lo, uint64_t nc8_hi,
    int max_steps,
    uint64_t *out_lo, uint64_t *out_hi
) {
    bb81 pass = {p_lo, p_hi & 0x1FFFFULL};
    bb81 nc0 = {nc0_lo, nc0_hi};
    bb81 nc8 = {nc8_lo, nc8_hi};
    bb81 vis = bb_and((bb81){s_lo, s_hi}, pass);
    bb81 front = vis;
    for (int step = 0; step < max_steps && bb_nz(front); ++step) {
        bb81 nxt = bb_and(bb_dilate(front, nc0, nc8), bb_and(pass, bb_not(vis)));
        if (!bb_nz(nxt)) break;
        vis = bb_or(vis, nxt);
        front = nxt;
    }
    *out_lo = vis.lo;
    *out_hi = vis.hi;
}

void c_voronoi(
    uint64_t m_lo, uint64_t m_hi,
    uint64_t o_lo, uint64_t o_hi,
    uint64_t p_lo, uint64_t p_hi,
    uint64_t nc0_lo, uint64_t nc0_hi,
    uint64_t nc8_lo, uint64_t nc8_hi,
    int *out_metrics
) {
    bb81 pass = {p_lo, p_hi & 0x1FFFFULL};
    bb81 nc0 = {nc0_lo, nc0_hi};
    bb81 nc8 = {nc8_lo, nc8_hi};
    bb81 mf = bb_and((bb81){m_lo, m_hi}, pass);
    bb81 of = bb_and((bb81){o_lo, o_hi}, pass);
    bb81 mv = mf, ov = of;
    bb81 mvor = {0ULL, 0ULL}, ovor = {0ULL, 0ULL};
    int conn = bb_nz(bb_and(mv, ov));

    while (bb_nz(mf) && bb_nz(of)) {
        bb81 mn = bb_and(bb_dilate(mf, nc0, nc8), bb_and(pass, bb_not(mv)));
        bb81 on = bb_and(bb_dilate(of, nc0, nc8), bb_and(pass, bb_not(ov)));
        if (!bb_nz(mn) && !bb_nz(on)) break;
        bb81 both = bb_and(mn, on);
        if (bb_nz(both) || bb_nz(bb_and(mn, ov)) || bb_nz(bb_and(on, mv))) conn = 1;
        bb81 prev_comb = bb_or(mv, ov);
        mvor = bb_or(mvor, bb_and(mn, bb_and(bb_not(ov), bb_not(both))));
        ovor = bb_or(ovor, bb_and(on, bb_and(bb_not(mv), bb_not(both))));
        mv = bb_or(mv, mn);
        ov = bb_or(ov, on);
        bb81 new_comb = bb_or(mv, ov);
        if (conn && bb_eq(new_comb, prev_comb)) {
            int cnt = bb_pop(new_comb);
            out_metrics[0] = bb_pop(mvor);
            out_metrics[1] = bb_pop(ovor);
            out_metrics[2] = cnt;
            out_metrics[3] = cnt;
            out_metrics[4] = 1;
            return;
        }
        mf = mn;
        of = on;
    }
    while (bb_nz(mf)) {
        bb81 mn = bb_and(bb_dilate(mf, nc0, nc8), bb_and(pass, bb_not(mv)));
        if (!bb_nz(mn)) break;
        if (bb_nz(bb_and(mn, ov))) conn = 1;
        bb81 prev_comb = bb_or(mv, ov);
        mvor = bb_or(mvor, bb_and(mn, bb_not(ov)));
        mv = bb_or(mv, mn);
        if (conn && bb_eq(bb_or(mv, ov), prev_comb)) {
            int cnt = bb_pop(prev_comb);
            out_metrics[0] = bb_pop(mvor);
            out_metrics[1] = bb_pop(ovor);
            out_metrics[2] = cnt;
            out_metrics[3] = cnt;
            out_metrics[4] = 1;
            return;
        }
        mf = mn;
    }
    while (bb_nz(of)) {
        bb81 on = bb_and(bb_dilate(of, nc0, nc8), bb_and(pass, bb_not(ov)));
        if (!bb_nz(on)) break;
        if (bb_nz(bb_and(on, mv))) conn = 1;
        bb81 prev_comb = bb_or(mv, ov);
        ovor = bb_or(ovor, bb_and(on, bb_not(mv)));
        ov = bb_or(ov, on);
        if (conn && bb_eq(bb_or(mv, ov), prev_comb)) {
            int cnt = bb_pop(prev_comb);
            out_metrics[0] = bb_pop(mvor);
            out_metrics[1] = bb_pop(ovor);
            out_metrics[2] = cnt;
            out_metrics[3] = cnt;
            out_metrics[4] = 1;
            return;
        }
        of = on;
    }
    out_metrics[0] = bb_pop(mvor);
    out_metrics[1] = bb_pop(ovor);
    out_metrics[2] = bb_pop(mv);
    out_metrics[3] = bb_pop(ov);
    out_metrics[4] = conn;
}
"""

_C_LIB: Optional[ctypes.CDLL] = None
_C_OUT_ARR = (ctypes.c_int * 5)()
_C_FLOOD_LO = ctypes.c_uint64()
_C_FLOOD_HI = ctypes.c_uint64()
_MASK64 = (1 << 64) - 1
_NC0_LO = NOT_COL_0 & _MASK64
_NC0_HI = NOT_COL_0 >> 64
_NC8_LO = NOT_COL_8 & _MASK64
_NC8_HI = NOT_COL_8 >> 64


def _try_load_c_kernel() -> Optional[ctypes.CDLL]:
    """Compile and load optional `_fast_eval.c` via ctypes when gcc/clang is available."""
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    try:
        cache_dir = Path(tempfile.gettempdir()) / "agentwars_fast_eval"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(_FAST_EVAL_C.encode("utf-8")).hexdigest()[:12]
        ext = ".dll" if os.name == "nt" else ".so"
        c_path = cache_dir / f"_fast_eval_{digest}.c"
        so_path = cache_dir / f"_fast_eval_{digest}{ext}"
        if not so_path.exists():
            c_path.write_text(_FAST_EVAL_C, encoding="utf-8")
            flags = ["-O3", "-shared", str(c_path), "-o", str(so_path)]
            if os.name != "nt":
                flags.insert(1, "-fPIC")
            subprocess.run([cc, *flags], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        lib = ctypes.CDLL(str(so_path))
        lib.c_flood_fill.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.c_voronoi.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
        ]
        return lib
    except Exception:
        return None


_C_LIB = _try_load_c_kernel()


def flood_fill_component(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Return the reachable 81-bit component mask from `start_mask` with inlined bit dilation."""
    if _C_LIB is not None:
        _C_LIB.c_flood_fill(
            start_mask & _MASK64, start_mask >> 64,
            passable_mask & _MASK64, passable_mask >> 64,
            _NC0_LO, _NC0_HI, _NC8_LO, _NC8_HI,
            max_steps,
            ctypes.byref(_C_FLOOD_LO), ctypes.byref(_C_FLOOD_HI),
        )
        return _C_FLOOD_LO.value | (_C_FLOOD_HI.value << 64)

    visited = start_mask & passable_mask
    frontier = visited
    not_c0 = NOT_COL_0
    not_c8 = NOT_COL_8
    all_m = ALL_CELLS_MASK
    for _ in range(max_steps):
        horiz = frontier | ((frontier & not_c0) >> 1) | ((frontier & not_c8) << 1)
        nxt = (horiz | (horiz >> COLS) | ((horiz << COLS) & all_m)) & passable_mask & ~visited
        if not nxt:
            break
        visited |= nxt
        frontier = nxt
    return visited


def flood_fill_area(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Compute reachable cell count using O(steps) 81-bit integer bitboard dilation."""
    return flood_fill_component(start_mask, passable_mask, max_steps=max_steps).bit_count()


def survival_capacity(pos: int, passable_mask: int) -> tuple[int, int, int]:
    """Compute (effective_capacity, component_mask, raw_area) for a closed chamber.

    In a tree-shaped component, a legal non-repeating route from ``pos`` can only
    follow one branch, so its exact capacity is the root's eccentricity plus one.
    General components retain a cheap leaf penalty as a conservative dead-end
    adjustment.
    """
    start_bit = 1 << pos
    comp = flood_fill_component(start_bit, passable_mask | start_bit)
    raw = comp.bit_count()
    if raw <= 2 or raw > 22:
        return raw, comp, raw

    leaves = 0
    degree_sum = 0
    m = comp & ~start_bit
    nmasks = NEIGHBOR_MASKS
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        degree = (nmasks[idx] & comp).bit_count()
        degree_sum += degree
        if degree <= 1:
            leaves += 1
        m ^= lsb

    root_degree = (nmasks[pos] & comp).bit_count()
    degree_sum += root_degree
    if root_degree <= 1:
        leaves += 1

    # A connected graph with |V|-1 edges is a tree. Counted degrees are twice
    # the edge count, so this detects the exact cases where branch choice is
    # irreversible without running a general longest-path search.
    if degree_sum == 2 * (raw - 1):
        visited = start_bit
        frontier = start_bit
        distance = 0
        not_c0 = NOT_COL_0
        not_c8 = NOT_COL_8
        all_m = ALL_CELLS_MASK
        while frontier:
            horiz = frontier | ((frontier & not_c0) >> 1) | ((frontier & not_c8) << 1)
            nxt = (horiz | (horiz >> COLS) | ((horiz << COLS) & all_m)) & comp & ~visited
            if not nxt:
                break
            distance += 1
            visited |= nxt
            frontier = nxt
        return distance + 1, comp, raw

    effective = raw - max(0, leaves - 1)
    return effective, comp, raw


def _voronoi_with_conn(
    my_start_mask: int,
    opp_start_mask: int,
    passable_mask: int,
) -> tuple[int, int, int, int, bool]:
    """Inlined dual-frontier bitboard BFS returning (my_vor, opp_vor, my_area, opp_area, connected)."""
    if _C_LIB is not None:
        _C_LIB.c_voronoi(
            my_start_mask & _MASK64, my_start_mask >> 64,
            opp_start_mask & _MASK64, opp_start_mask >> 64,
            passable_mask & _MASK64, passable_mask >> 64,
            _NC0_LO, _NC0_HI, _NC8_LO, _NC8_HI,
            _C_OUT_ARR,
        )
        return _C_OUT_ARR[0], _C_OUT_ARR[1], _C_OUT_ARR[2], _C_OUT_ARR[3], bool(_C_OUT_ARR[4])

    my_front = my_start_mask & passable_mask
    opp_front = opp_start_mask & passable_mask
    my_vor_m = 0
    opp_vor_m = 0
    unvis_my = passable_mask ^ my_front
    unvis_opp = passable_mask ^ opp_front
    unvis_both = passable_mask ^ (my_front | opp_front)
    connected = bool(my_front & opp_front)

    not_c0 = NOT_COL_0
    not_c8 = NOT_COL_8

    while my_front and opp_front:
        mh = my_front | ((my_front & not_c0) >> 1) | ((my_front & not_c8) << 1)
        my_next = (mh | (mh >> 9) | (mh << 9)) & unvis_my
        oh = opp_front | ((opp_front & not_c0) >> 1) | ((opp_front & not_c8) << 1)
        opp_next = (oh | (oh >> 9) | (oh << 9)) & unvis_opp

        if not my_next and not opp_next:
            break

        unvis_my ^= my_next
        unvis_opp ^= opp_next
        m_add = my_next & unvis_opp
        o_add = opp_next & unvis_my
        if not connected and (m_add != my_next or o_add != opp_next):
            connected = True
        my_vor_m |= m_add
        opp_vor_m |= o_add

        new_seen = (my_next | opp_next) & unvis_both
        if connected and not new_seen:
            cnt = (passable_mask ^ unvis_both).bit_count()
            return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
        unvis_both ^= new_seen
        my_front = my_next
        opp_front = opp_next

    if my_front:
        while my_front:
            mh = my_front | ((my_front & not_c0) >> 1) | ((my_front & not_c8) << 1)
            my_next = (mh | (mh >> 9) | (mh << 9)) & unvis_my
            if not my_next:
                break
            unvis_my ^= my_next
            m_add = my_next & unvis_opp
            if not connected and m_add != my_next:
                connected = True
            my_vor_m |= m_add
            new_seen = my_next & unvis_both
            if connected and not new_seen:
                cnt = (passable_mask ^ unvis_both).bit_count()
                return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
            unvis_both ^= new_seen
            my_front = my_next
    elif opp_front:
        while opp_front:
            oh = opp_front | ((opp_front & not_c0) >> 1) | ((opp_front & not_c8) << 1)
            opp_next = (oh | (oh >> 9) | (oh << 9)) & unvis_opp
            if not opp_next:
                break
            unvis_opp ^= opp_next
            o_add = opp_next & unvis_my
            if not connected and o_add != opp_next:
                connected = True
            opp_vor_m |= o_add
            new_seen = opp_next & unvis_both
            if connected and not new_seen:
                cnt = (passable_mask ^ unvis_both).bit_count()
                return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
            unvis_both ^= new_seen
            opp_front = opp_next

    return (
        my_vor_m.bit_count(),
        opp_vor_m.bit_count(),
        (passable_mask ^ unvis_my).bit_count(),
        (passable_mask ^ unvis_opp).bit_count(),
        connected,
    )


def voronoi_territory(
    my_start_mask: int,
    opp_start_mask: int,
    passable_mask: int,
) -> tuple[int, int, int, int]:
    """Inlined simultaneous bitboard BFS returning (my_voronoi, opp_voronoi, my_total, opp_total)."""
    my_vor, opp_vor, my_area, opp_area, _ = _voronoi_with_conn(
        my_start_mask, opp_start_mask, passable_mask
    )
    return my_vor, opp_vor, my_area, opp_area


def _is_portal_cell(pos: int, deg_mask: int) -> bool:
    """Detect 1-square NavMesh portal: degree-2 cell whose 2 exits are non-adjacent."""
    lsb1 = deg_mask & -deg_mask
    rest = deg_mask ^ lsb1
    if not rest:
        return False
    idx1 = lsb1.bit_length() - 1
    return not (NEIGHBOR_MASKS[idx1] & rest)


def _cut_branch_discount(
    pos: int,
    deg1_mask: int,
    area: int,
    pass_no_pos: int,
) -> float:
    """Discount unreachable branch area when `pos` sits on a true 1-cut chokepoint."""
    if not _is_portal_cell(pos, deg1_mask):
        return 0.0
    ex1 = deg1_mask & -deg1_mask
    ex2 = deg1_mask ^ ex1
    comp1 = flood_fill_component(ex1, pass_no_pos, max_steps=16)
    if comp1 & ex2:
        return 0.0
    sz1 = comp1.bit_count()
    sz2 = max(1, area - 1 - sz1)
    unusable = sz1 if sz1 < sz2 else sz2
    return unusable * _CUT_DISCOUNT


def evaluate_raw_state(
    pos_a: int,
    pos_b: int,
    obstacles: int,
    trails: int,
    bomb_owner: int,
    bomb_pickup_active: bool,
    placed_bomb_cell: int,
    placed_bomb_placed_turn: int,
    placed_bomb_blast_turn: int,
    turn: int,
    winner: int | None,
    player: int,
    vor_scale: float = 12.0,
) -> float:
    """Zero-allocation evaluation directly on primitive bitboard ints."""
    if winner is not None:
        if winner == player:
            return WIN_SCORE
        if winner == -player:
            return -WIN_SCORE
        return 0.0

    my_pos, opp_pos = (pos_a, pos_b) if player == 1 else (pos_b, pos_a)

    pb_mask = (1 << placed_bomb_cell) if placed_bomb_cell >= 0 else 0
    passable = ALL_CELLS_MASK & ~(obstacles | trails | pb_mask)

    nmasks = NEIGHBOR_MASKS
    my_bit = 1 << my_pos
    opp_bit = 1 << opp_pos
    pass_no_pos = passable & ~my_bit & ~opp_bit

    my_deg1_mask = nmasks[my_pos] & pass_no_pos
    opp_deg1_mask = nmasks[opp_pos] & pass_no_pos
    my_deg1 = my_deg1_mask.bit_count()
    opp_deg1 = opp_deg1_mask.bit_count()

    if my_deg1 == 0 and opp_deg1 == 0:
        return 0.0
    if my_deg1 == 0:
        return -WIN_SCORE * 0.95
    if opp_deg1 == 0:
        return WIN_SCORE * 0.95

    pass_all = passable | my_bit | opp_bit
    if my_pos < opp_pos:
        ckey = (my_pos, opp_pos, pass_all)
        cached = _VOR_CACHE.get(ckey)
        if cached is not None:
            my_vor, opp_vor, my_area, opp_area, connected, my_deg2, opp_deg2, my_cut, opp_cut = cached
        else:
            nc0 = NOT_COL_0
            nc8 = NOT_COL_8
            all_m = ALL_CELLS_MASK
            mh = my_deg1_mask | ((my_deg1_mask & nc0) >> 1) | ((my_deg1_mask & nc8) << 1)
            my_deg2_mask = (mh | (mh >> 9) | ((mh << 9) & all_m)) & pass_no_pos
            my_deg2 = my_deg2_mask.bit_count()
            oh = opp_deg1_mask | ((opp_deg1_mask & nc0) >> 1) | ((opp_deg1_mask & nc8) << 1)
            opp_deg2_mask = (oh | (oh >> 9) | ((oh << 9) & all_m)) & pass_no_pos
            opp_deg2 = opp_deg2_mask.bit_count()

            if _C_LIB is not None:
                my_vor, opp_vor, my_area, opp_area, connected = _voronoi_with_conn(my_bit, opp_bit, pass_all)
            else:
                my_vor, opp_vor, my_area, opp_area, connected = _voronoi_with_steps(
                    my_pos, opp_pos, my_bit, opp_bit,
                    my_deg1_mask, opp_deg1_mask, my_deg2_mask, opp_deg2_mask, pass_all,
                )
            my_cut = _cut_branch_discount(my_pos, my_deg1_mask, my_area, pass_no_pos) if (my_deg1 == 2 and my_area >= 12) else 0.0
            opp_cut = _cut_branch_discount(opp_pos, opp_deg1_mask, opp_area, pass_no_pos) if (opp_deg1 == 2 and opp_area >= 12) else 0.0
            if len(_VOR_CACHE) >= _VOR_CACHE_LIMIT:
                _VOR_CACHE.clear()
            _VOR_CACHE[ckey] = (my_vor, opp_vor, my_area, opp_area, connected, my_deg2, opp_deg2, my_cut, opp_cut)
    else:
        ckey = (opp_pos, my_pos, pass_all)
        cached = _VOR_CACHE.get(ckey)
        if cached is not None:
            opp_vor, my_vor, opp_area, my_area, connected, opp_deg2, my_deg2, opp_cut, my_cut = cached
        else:
            nc0 = NOT_COL_0
            nc8 = NOT_COL_8
            all_m = ALL_CELLS_MASK
            mh = my_deg1_mask | ((my_deg1_mask & nc0) >> 1) | ((my_deg1_mask & nc8) << 1)
            my_deg2_mask = (mh | (mh >> 9) | ((mh << 9) & all_m)) & pass_no_pos
            my_deg2 = my_deg2_mask.bit_count()
            oh = opp_deg1_mask | ((opp_deg1_mask & nc0) >> 1) | ((opp_deg1_mask & nc8) << 1)
            opp_deg2_mask = (oh | (oh >> 9) | ((oh << 9) & all_m)) & pass_no_pos
            opp_deg2 = opp_deg2_mask.bit_count()

            if _C_LIB is not None:
                opp_vor, my_vor, opp_area, my_area, connected = _voronoi_with_conn(opp_bit, my_bit, pass_all)
            else:
                opp_vor, my_vor, opp_area, my_area, connected = _voronoi_with_steps(
                    opp_pos, my_pos, opp_bit, my_bit,
                    opp_deg1_mask, my_deg1_mask, opp_deg2_mask, my_deg2_mask, pass_all,
                )
            my_cut = _cut_branch_discount(my_pos, my_deg1_mask, my_area, pass_no_pos) if (my_deg1 == 2 and my_area >= 12) else 0.0
            opp_cut = _cut_branch_discount(opp_pos, opp_deg1_mask, opp_area, pass_no_pos) if (opp_deg1 == 2 and opp_area >= 12) else 0.0
            if len(_VOR_CACHE) >= _VOR_CACHE_LIMIT:
                _VOR_CACHE.clear()
            _VOR_CACHE[ckey] = (opp_vor, my_vor, opp_area, my_area, connected, opp_deg2, my_deg2, opp_cut, my_cut)

    # Disconnected endgame regime
    if not connected and bomb_owner == 0 and placed_bomb_cell < 0 and not bomb_pickup_active:
        my_cap, _, _ = survival_capacity(my_pos, passable & ~opp_bit)
        opp_cap, _, _ = survival_capacity(opp_pos, passable & ~my_bit)
        score = 22.0 * (my_cap - opp_cap) + 1.5 * (my_area - opp_area) + _DEG1_W * (my_deg1 - opp_deg1)
        if my_deg1 == 1:
            score -= _DEG1_PEN
        if opp_deg1 == 1:
            score += _OPP_DEG1_BON
        return score

    # Cut-vertex branch discount when degree == 2 on a 1-wide portal
    eff_my_area = my_area - my_cut
    eff_opp_area = opp_area - opp_cut

    score = (
        vor_scale * (my_vor - opp_vor)
        + _AREA_W * (eff_my_area - eff_opp_area)
        + _DEG1_W * (my_deg1 - opp_deg1)
        + _DEG2_W * (my_deg2 - opp_deg2)
        + _CENTER_W * (_CELL_CENTRALITY[my_pos] - _CELL_CENTRALITY[opp_pos])
    )

    if my_deg1 == 1:
        score -= _DEG1_PEN
    elif my_deg1 == 2 and _is_portal_cell(my_pos, my_deg1_mask):
        if _CHEB_TABLE[my_pos * 81 + opp_pos] <= 3:
            score -= _PORTAL_PEN
    if opp_deg1 == 1:
        score += _OPP_DEG1_BON

    # Pocket entrapment penalty
    if my_area < 8 and opp_area > my_area + 4:
        score -= (10 - my_area) * _POCKET_W
    if opp_area < 8 and my_area > opp_area + 4:
        score += (10 - opp_area) * _POCKET_W

    # Bomb pickup race at (4,4)
    if bomb_pickup_active:
        my_d = _CHEB_TABLE[my_pos * 81 + CENTER_CELL]
        opp_d = _CHEB_TABLE[opp_pos * 81 + CENTER_CELL]
        score += _PICKUP_W * (opp_d - my_d)
    else:
        score += 0.6 * (
            _CHEB_TABLE[opp_pos * 81 + CENTER_CELL] - _CHEB_TABLE[my_pos * 81 + CENTER_CELL]
        )

    # Bomb ownership advantage
    if bomb_owner == player:
        score += _BOMB_OWN_W
    elif bomb_owner == -player:
        score -= _BOMB_OWN_W

    # Placed bomb blast hazard
    if placed_bomb_cell >= 0:
        bmask = BLAST_MASKS[placed_bomb_cell]
        in_blast_me = bool(bmask & my_bit)
        in_blast_opp = bool(bmask & opp_bit)
        if placed_bomb_blast_turn >= 0:
            turns_left = placed_bomb_blast_turn - turn
            if turns_left <= 0:
                if in_blast_me and not in_blast_opp:
                    return -WIN_SCORE * 0.9
                if in_blast_opp and not in_blast_me:
                    return WIN_SCORE * 0.9
            elif turns_left == 1 and in_blast_me:
                if (my_deg1_mask & ~bmask) == 0:
                    return -WIN_SCORE * 0.9
                if my_deg1 <= 1:
                    score -= 85.0
        else:
            if turn - placed_bomb_placed_turn >= 1:
                if in_blast_me:
                    score -= 2500.0
                if in_blast_opp and (opp_deg1_mask & ~bmask) == 0:
                    score += 45.0

    return score


def _voronoi_with_steps(
    my_pos: int,
    opp_pos: int,
    my_bit: int,
    opp_bit: int,
    my_deg1_mask: int,
    opp_deg1_mask: int,
    my_deg2_mask: int,
    opp_deg2_mask: int,
    pass_all: int,
) -> tuple[int, int, int, int, bool]:
    """Voronoi BFS reusing precomputed Step 1 and Step 2 masks when players are non-adjacent."""
    nc0 = NOT_COL_0
    nc8 = NOT_COL_8

    if _CHEB_TABLE[my_pos * 81 + opp_pos] >= 3:
        both1 = my_deg1_mask & opp_deg1_mask
        my_vor_m = my_deg1_mask ^ both1
        opp_vor_m = opp_deg1_mask ^ both1
        my_vis = my_bit | my_deg1_mask
        opp_vis = opp_bit | opp_deg1_mask
        connected = bool(both1)

        my_next2 = my_deg2_mask & ~my_vis
        opp_next2 = opp_deg2_mask & ~opp_vis
        my_vis |= my_next2
        opp_vis |= opp_next2
        if not connected and (my_vis & opp_vis):
            connected = True
        my_vor_m |= my_next2 ^ (my_next2 & opp_vis)
        opp_vor_m |= opp_next2 ^ (opp_next2 & my_vis)
        my_front = my_next2
        opp_front = opp_next2
    else:
        my_front = my_bit
        opp_front = opp_bit
        my_vis = my_bit
        opp_vis = opp_bit
        my_vor_m = 0
        opp_vor_m = 0
        connected = False

    unvis_my = pass_all ^ my_vis
    unvis_opp = pass_all ^ opp_vis
    unvis_both = pass_all ^ (my_vis | opp_vis)

    while my_front and opp_front:
        mh = my_front | ((my_front & nc0) >> 1) | ((my_front & nc8) << 1)
        my_next = (mh | (mh >> 9) | (mh << 9)) & unvis_my
        oh = opp_front | ((opp_front & nc0) >> 1) | ((opp_front & nc8) << 1)
        opp_next = (oh | (oh >> 9) | (oh << 9)) & unvis_opp
        if not my_next and not opp_next:
            break
        unvis_my ^= my_next
        unvis_opp ^= opp_next
        m_add = my_next & unvis_opp
        o_add = opp_next & unvis_my
        if not connected and (m_add != my_next or o_add != opp_next):
            connected = True
        my_vor_m |= m_add
        opp_vor_m |= o_add
        new_seen = (my_next | opp_next) & unvis_both
        if connected and not new_seen:
            cnt = (pass_all ^ unvis_both).bit_count()
            return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
        unvis_both ^= new_seen
        my_front = my_next
        opp_front = opp_next

    if my_front:
        while my_front:
            mh = my_front | ((my_front & nc0) >> 1) | ((my_front & nc8) << 1)
            my_next = (mh | (mh >> 9) | (mh << 9)) & unvis_my
            if not my_next:
                break
            unvis_my ^= my_next
            m_add = my_next & unvis_opp
            if not connected and m_add != my_next:
                connected = True
            my_vor_m |= m_add
            new_seen = my_next & unvis_both
            if connected and not new_seen:
                cnt = (pass_all ^ unvis_both).bit_count()
                return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
            unvis_both ^= new_seen
            my_front = my_next
    elif opp_front:
        while opp_front:
            oh = opp_front | ((opp_front & nc0) >> 1) | ((opp_front & nc8) << 1)
            opp_next = (oh | (oh >> 9) | (oh << 9)) & unvis_opp
            if not opp_next:
                break
            unvis_opp ^= opp_next
            o_add = opp_next & unvis_my
            if not connected and o_add != opp_next:
                connected = True
            opp_vor_m |= o_add
            new_seen = opp_next & unvis_both
            if connected and not new_seen:
                cnt = (pass_all ^ unvis_both).bit_count()
                return my_vor_m.bit_count(), opp_vor_m.bit_count(), cnt, cnt, True
            unvis_both ^= new_seen
            opp_front = opp_next

    return (
        my_vor_m.bit_count(),
        opp_vor_m.bit_count(),
        (pass_all ^ unvis_my).bit_count(),
        (pass_all ^ unvis_opp).bit_count(),
        connected,
    )


def evaluate_isolation_state(state: IsolationArenaState, player: int) -> float:
    """Evaluate an IsolationArenaState from `player`'s perspective."""
    return evaluate_raw_state(
        pos_a=state.pos_a,
        pos_b=state.pos_b,
        obstacles=state.obstacles,
        trails=state.trails,
        bomb_owner=state.bomb_owner,
        bomb_pickup_active=state.bomb_pickup_active,
        placed_bomb_cell=state.placed_bomb_cell,
        placed_bomb_placed_turn=state.placed_bomb_placed_turn,
        placed_bomb_blast_turn=state.placed_bomb_blast_turn,
        turn=state.turn,
        winner=state._winner,
        player=player,
    )
