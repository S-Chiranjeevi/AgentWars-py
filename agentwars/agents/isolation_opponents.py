"""16 diverse hardcore opponent bots for Isolation Arena (9x9 Fog + Bomb)."""

from __future__ import annotations

import random
from typing import Any, Callable, Optional

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.agents.isolation_bomb import best_bomb_countdown, can_escape_own_bomb
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    Action,
    IsolationArenaState,
    IsolationObservation,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import (
    _CELL_CENTRALITY,
    evaluate_raw_state,
    flood_fill_area,
    survival_capacity,
    voronoi_territory,
)


def _cell_deg(cell: int, passable: int) -> int:
    return (NEIGHBOR_MASKS[cell] & passable).bit_count()


class IsolationOpponentTracker:
    """Per-match fog memory so hardcore bots remember seen trails and opponent position."""

    def __init__(self) -> None:
        self.remembered_trails: int = 0
        self.last_seen_opp: Optional[int] = None
        self.last_seen_turn: int = 0
        self.prev_pickup_active: bool = True
        self.last_placed_bomb: Optional[int] = None

    def update(self, obs: IsolationObservation) -> tuple[int, int]:
        if self.last_placed_bomb is not None and obs.placed_bomb_cell is None:
            self.remembered_trails &= ~BLAST_MASKS[self.last_placed_bomb]
            self.last_placed_bomb = None
        if obs.placed_bomb_cell is not None:
            self.last_placed_bomb = obs.placed_bomb_cell
        if obs.bomb_pickup_pos == CENTER_CELL:
            self.remembered_trails &= ~(1 << CENTER_CELL)

        self.remembered_trails = (self.remembered_trails & ~obs.visible_mask) | obs.visible_trails
        if obs.opp_pos is not None:
            self.last_seen_opp = obs.opp_pos
            self.last_seen_turn = obs.turn
            opp_est = obs.opp_pos
        elif self.last_seen_opp is not None and not (obs.visible_mask & (1 << self.last_seen_opp)):
            opp_est = self.last_seen_opp
        else:
            opp_est = obs.opp_start_pos

        passable = ALL_CELLS_MASK & ~(obs.obstacles | self.remembered_trails | (1 << obs.my_pos))
        if obs.placed_bomb_cell is not None:
            passable &= ~(1 << obs.placed_bomb_cell)
        self.prev_pickup_active = obs.bomb_pickup_pos == CENTER_CELL
        return passable, opp_est


def _safe_move_candidates(obs: IsolationObservation, legal: list[Action]) -> list[Action]:
    moves = [a for a in legal if a[0] == "move"]
    if not moves:
        return list(legal)
    if (
        obs.placed_bomb_cell is not None
        and obs.placed_bomb_placed_turn is not None
        and (obs.turn - obs.placed_bomb_placed_turn) >= 1
    ):
        blast = BLAST_MASKS[obs.placed_bomb_cell]
        outside = [a for a in moves if not (blast & (1 << a[1]))]
        if outside:
            return outside
    return moves


def _build_opp_arena_state(
    obs: IsolationObservation,
    trails: int,
    opp_est: int,
) -> IsolationArenaState:
    pos_a = obs.my_pos if obs.my_player == 1 else opp_est
    pos_b = opp_est if obs.my_player == 1 else obs.my_pos
    pb_cell = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
    pb_placed = obs.placed_bomb_placed_turn if obs.placed_bomb_placed_turn is not None else -1
    pb_blast = -1
    pb_owner = 0
    if pb_cell >= 0:
        if obs.my_bomb_countdown is not None:
            pb_blast = obs.turn + obs.my_bomb_countdown
            pb_owner = obs.my_player
        else:
            pb_owner = -obs.my_player
    eff_owner = obs.my_player if obs.i_have_bomb else 0
    return IsolationArenaState(
        turn=obs.turn,
        pos_a=pos_a,
        pos_b=pos_b,
        obstacles=obs.obstacles,
        trails=trails,
        bomb_owner=eff_owner,
        bomb_pickup_active=(obs.bomb_pickup_pos is not None),
        placed_bomb_cell=pb_cell,
        placed_bomb_placed_turn=pb_placed,
        placed_bomb_blast_turn=pb_blast,
        player=obs.my_player,
        winner=obs.winner,
        my_player=obs.my_player,
    )


def _voronoi_1ply_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        mv, ov, ma, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        deg = _cell_deg(tgt, passable)
        sc = 10.0 * (mv - ov) + 4.0 * ma + 3.0 * deg + _CELL_CENTRALITY[tgt]
        if obs.bomb_pickup_pos == CENTER_CELL:
            sc += 5.0 * (8 - chebyshev_dist(tgt, CENTER_CELL))
        if deg == 1:
            sc -= 25.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _voronoi_2ply_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    if obs.i_have_bomb and obs.placed_bomb_cell is None:
        st = _build_opp_arena_state(obs, tracker.remembered_trails, opp_est)
        b_res = best_bomb_countdown(st, obs.my_player)
        if b_res is not None and b_res[1] >= 120.0 and ("bomb", b_res[0]) in legal:
            return ("bomb", b_res[0])

    moves = _safe_move_candidates(obs, legal)
    opp_mask = NEIGHBOR_MASKS[opp_est] & passable
    opp_cells: list[int] = []
    m = opp_mask
    while m:
        lsb = m & -m
        opp_cells.append(lsb.bit_length() - 1)
        m ^= lsb
    if not opp_cells:
        return _voronoi_1ply_choose(obs, legal, rng, tracker)

    best, best_sc = moves[0], -1e18
    pb = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
    pb_p = obs.placed_bomb_placed_turn if obs.placed_bomb_placed_turn is not None else -1
    pb_b = (obs.turn + obs.my_bomb_countdown) if obs.my_bomb_countdown is not None else -1
    bomb_owner = obs.my_player if obs.i_have_bomb else 0
    trails_base = tracker.remembered_trails | (1 << obs.my_pos) | (1 << opp_est)
    for act in moves:
        if act[0] != "move":
            continue
        tgt = act[1]
        nxt_pass = passable & ~(1 << tgt)
        worst_sc = 1e18
        for oc in opp_cells[:5]:
            if tgt == oc:
                val = -5000.0
            else:
                pa = tgt if obs.my_player == 1 else oc
                pb_pos = oc if obs.my_player == 1 else tgt
                val = evaluate_raw_state(
                    pa,
                    pb_pos,
                    obs.obstacles,
                    trails_base,
                    bomb_owner,
                    obs.bomb_pickup_pos is not None,
                    pb,
                    pb_p,
                    pb_b,
                    obs.turn + 1,
                    None,
                    obs.my_player,
                )
            if val < worst_sc:
                worst_sc = val
        # tie-break by survival capacity
        cap, _, _ = survival_capacity(tgt, nxt_pass)
        total = worst_sc + 0.5 * cap
        if total > best_sc:
            best_sc, best = total, act
    return best


def _bomb_rusher_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, _ = tracker.update(obs)
    if obs.i_have_bomb and obs.opp_pos is not None and chebyshev_dist(obs.my_pos, obs.opp_pos) <= 2:
        for cd in (2, 3):
            if ("bomb", cd) in legal and can_escape_own_bomb(
                obs.my_pos, obs.obstacles, tracker.remembered_trails, obs.opp_pos, cd
            ):
                return ("bomb", cd)
    moves = _safe_move_candidates(obs, legal)
    if obs.bomb_pickup_pos == CENTER_CELL and moves:
        safe_rush = [a for a in moves if _cell_deg(a[1], passable) >= 2]
        pool = safe_rush or moves
        return min(pool, key=lambda a: (chebyshev_dist(a[1], CENTER_CELL), -_cell_deg(a[1], passable)))
    return max(moves, key=lambda a: (_cell_deg(a[1], passable), _CELL_CENTRALITY[a[1]]))


def _bomb_trapper_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    if obs.i_have_bomb and obs.placed_bomb_cell is None:
        st = _build_opp_arena_state(obs, tracker.remembered_trails, opp_est)
        res = best_bomb_countdown(st, obs.my_player)
        if res is not None and res[1] >= 35.0 and ("bomb", res[0]) in legal:
            return ("bomb", res[0])
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        mv, ov, ma, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        deg = _cell_deg(tgt, passable)
        sc = 11.0 * (mv - ov) + 4.0 * ma + 3.5 * deg
        if obs.bomb_pickup_pos == CENTER_CELL and _cell_deg(tgt, passable) >= 2:
            sc += 9.0 * (8 - chebyshev_dist(tgt, CENTER_CELL))
        elif obs.i_have_bomb:
            # Close range positioning for lethal trap
            sc += max(0.0, 6.0 - chebyshev_dist(tgt, opp_est)) * 4.5
        if deg <= 1:
            sc -= 35.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _wall_breaker_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    if obs.i_have_bomb and obs.placed_bomb_cell is None:
        area_now = flood_fill_area(1 << obs.my_pos, passable | (1 << obs.my_pos))
        blast = BLAST_MASKS[obs.my_pos]
        area_after = flood_fill_area(1 << obs.my_pos, passable | (1 << obs.my_pos) | (blast & ~obs.obstacles))
        if area_after >= area_now + 5 or (obs.opp_pos is not None and chebyshev_dist(obs.my_pos, obs.opp_pos) <= 1):
            for cd in (3, 2, 4):
                if ("bomb", cd) in legal and can_escape_own_bomb(
                    obs.my_pos, obs.obstacles, tracker.remembered_trails, opp_est, cd
                ):
                    return ("bomb", cd)
    return _voronoi_1ply_choose(obs, legal, rng, tracker)


def _bridge_cutter_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    opp_area_before = flood_fill_area(1 << opp_est, passable | (1 << opp_est))
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        p_after = passable & ~(1 << tgt)
        mv, ov, ma, oa = voronoi_territory(1 << tgt, 1 << opp_est, p_after | (1 << opp_est))
        cut_gain = opp_area_before - oa
        deg = _cell_deg(tgt, p_after)
        opp_mob = _cell_deg(opp_est, p_after & ~(1 << tgt))
        sc = 12.0 * cut_gain + 9.0 * (mv - ov) + 3.0 * ma + 3.0 * deg - 6.0 * opp_mob
        if deg <= 1:
            sc -= 40.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _hunter_stalker_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        mv, ov, ma, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        deg = _cell_deg(tgt, passable)
        d = chebyshev_dist(tgt, opp_est)
        sc = 8.0 * (mv - ov) + 4.0 * ma + 4.0 * deg - 6.5 * d
        if obs.bomb_pickup_pos == CENTER_CELL:
            sc += 4.0 * (8 - chebyshev_dist(tgt, CENTER_CELL))
        if deg <= 1:
            sc -= 45.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _center_fortress_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        mv, ov, ma, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        deg = _cell_deg(tgt, passable)
        cd = chebyshev_dist(tgt, CENTER_CELL)
        sc = 7.5 * (mv - ov) + 3.5 * ma + 3.0 * deg + 11.0 * (4 - cd)
        if cd <= 1 and deg >= 2:
            sc += 12.0
        if deg <= 1:
            sc -= 35.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _fog_ghost_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        cap, _, _ = survival_capacity(tgt, passable)
        deg = _cell_deg(tgt, passable)
        d = chebyshev_dist(tgt, opp_est)
        in_opp_view = d <= 2
        local_open = (VIEW_MASKS[tgt] & passable).bit_count()
        sc = 6.0 * cap + 5.0 * deg + 1.5 * local_open + _CELL_CENTRALITY[tgt] * 3.0
        if in_opp_view:
            # Stay concealed outside 5x5 fog unless close range wins Voronoi cleanly
            mv, ov, _, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
            if mv <= ov + 2:
                sc -= 14.0
        if deg <= 1:
            sc -= 40.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _floodfill_pro_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    pass2 = passable & ~(1 << obs.my_pos)
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        cap1, comp1, _ = survival_capacity(tgt, pass2)
        deg1 = _cell_deg(tgt, pass2)
        m = NEIGHBOR_MASKS[tgt] & pass2
        best_c2 = 0
        best_d2 = 0
        while m:
            lsb = m & -m
            nxt = lsb.bit_length() - 1
            m ^= lsb
            d2 = _cell_deg(nxt, pass2 & ~(1 << tgt))
            c2, _, _ = survival_capacity(nxt, pass2 & ~(1 << tgt))
            if d2 > best_d2:
                best_d2 = d2
            if c2 > best_c2:
                best_c2 = c2
        mv, ov, _, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        sc = 10.0 * cap1 + 6.0 * best_c2 + 5.0 * deg1 + 3.0 * best_d2 + 4.5 * (mv - ov)
        if not (comp1 & (1 << opp_est)):
            sc += 8.0 * cap1  # Pure solo chamber maximization
        if deg1 <= 1:
            sc -= 45.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _edge_python_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    """Space-conserving serpentine coil: hug existing walls/trails without cutting off open room."""
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    blocked_all = ALL_CELLS_MASK & ~passable
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        cap, _, _ = survival_capacity(tgt, passable)
        deg = _cell_deg(tgt, passable)
        adj_blocked = (NEIGHBOR_MASKS[tgt] & blocked_all).bit_count()
        tr, tc = divmod(tgt, 9)
        on_rim = 1 if (tr in (0, 8) or tc in (0, 8)) else 0
        mv, ov, _, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        sc = 7.0 * cap + 5.0 * (mv - ov) + 4.0 * deg + 3.5 * adj_blocked + 2.5 * on_rim
        if deg <= 1:
            sc -= 50.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _parity_controller_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    """Checkerboard parity + Voronoi controller for razor-thin endgames."""
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        cap, comp, raw = survival_capacity(tgt, passable)
        deg = _cell_deg(tgt, passable)
        # Count color balance in reachable component (excluding tgt)
        rest = comp & ~(1 << tgt)
        parity_bonus = 0.0
        if 0 < raw <= 30:
            evens = 0
            odds = 0
            m = rest
            while m:
                lsb = m & -m
                c = lsb.bit_length() - 1
                m ^= lsb
                if ((c // 9) + (c % 9)) & 1:
                    odds += 1
                else:
                    evens += 1
            tgt_odd = ((tgt // 9) + (tgt % 9)) & 1
            # Prefer stepping onto the majority-color half to avoid premature dead parity
            parity_bonus = 6.0 if ((tgt_odd == 0 and evens >= odds) or (tgt_odd == 1 and odds >= evens)) else 0.0
        mv, ov, ma, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        sc = 9.0 * (mv - ov) + 5.5 * cap + 3.5 * deg + parity_bonus + _CELL_CENTRALITY[tgt]
        if deg <= 1:
            sc -= 40.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _greedy_mob2_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    passable, _ = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    best, best_sc = moves[0], -1e18
    pass2 = passable & ~(1 << obs.my_pos)
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        deg1 = _cell_deg(tgt, pass2)
        m = NEIGHBOR_MASKS[tgt] & pass2
        best_d2 = 0
        while m:
            lsb = m & -m
            nxt = lsb.bit_length() - 1
            m ^= lsb
            d2 = _cell_deg(nxt, pass2 & ~(1 << tgt))
            if d2 > best_d2:
                best_d2 = d2
        sc = 6.0 * deg1 + 4.0 * best_d2 + _CELL_CENTRALITY[tgt] * 1.5
        if deg1 <= 1:
            sc -= 30.0
        if sc > best_sc:
            best_sc, best = sc, act
    return best


def _mc_rollout_choose(
    obs: IsolationObservation,
    legal: list[Action],
    rng: random.Random,
    tracker: IsolationOpponentTracker,
    **_: Any,
) -> Action:
    """Fast guided 8-ply Monte Carlo rollout evaluator."""
    passable, opp_est = tracker.update(obs)
    moves = _safe_move_candidates(obs, legal)
    if len(moves) == 1:
        return moves[0]

    best, best_sc = moves[0], -1e18
    nmasks = NEIGHBOR_MASKS
    for act in moves:
        tgt = act[1]
        if act[0] != "move":
            continue
        total_len = 0.0
        rollouts = 6
        for _ in range(rollouts):
            my_c = tgt
            opp_c = opp_est
            p_sim = passable & ~(1 << tgt)
            survived = 0
            for _ply in range(10):
                mm = nmasks[my_c] & p_sim & ~(1 << opp_c)
                if not mm:
                    break
                # Biased random selection toward higher degree cells
                cands = []
                while mm:
                    lsb = mm & -mm
                    ci = lsb.bit_length() - 1
                    mm ^= lsb
                    cands.append((_cell_deg(ci, p_sim), ci))
                cands.sort(reverse=True)
                pick = cands[0][1] if (len(cands) == 1 or rng.random() < 0.72) else rng.choice(cands)[1]
                p_sim &= ~(1 << pick)
                my_c = pick
                survived += 1
                om = nmasks[opp_c] & p_sim & ~(1 << my_c)
                if om:
                    ocands = []
                    while om:
                        lsb = om & -om
                        oci = lsb.bit_length() - 1
                        om ^= lsb
                        ocands.append((_cell_deg(oci, p_sim), oci))
                    ocands.sort(reverse=True)
                    opick = ocands[0][1] if (len(ocands) == 1 or rng.random() < 0.75) else rng.choice(ocands)[1]
                    p_sim &= ~(1 << opick)
                    opp_c = opick
                else:
                    survived += 6  # Bonus for trapping simulated opponent
                    break
            total_len += survived
        mv, ov, _, _ = voronoi_territory(1 << tgt, 1 << opp_est, passable | (1 << opp_est))
        sc = (total_len / rollouts) * 14.0 + 6.0 * (mv - ov) + _CELL_CENTRALITY[tgt]
        if sc > best_sc:
            best_sc, best = sc, act
    return best


class HardcoreOpponentWrapper:
    """Unified stateful wrapper for all 16 hardcore opponents (+ alias support)."""

    def __init__(self, key: str, label: str, style: str, chooser: Callable[..., Action], depth_agent: Optional[IsolationMasterAgent] = None) -> None:
        self.key = key
        self.label = label
        self.style = style
        self._chooser = chooser
        self._agent = depth_agent
        self.tracker = IsolationOpponentTracker()

    def reset(self) -> None:
        self.tracker = IsolationOpponentTracker()
        if self._agent is not None:
            self._agent.reset()

    def choose_action(
        self,
        obs: IsolationObservation,
        legal: list[Action],
        rng: random.Random,
        time_limit: float = 0.15,
    ) -> Action:
        if self._agent is not None:
            return self._agent.choose_action_from_obs(obs, valid_actions=legal, time_limit=time_limit)
        return self._chooser(obs, legal, rng, self.tracker, time_limit=time_limit)


OPPONENT_SPECS: list[tuple[str, str, str, Callable[[], HardcoreOpponentWrapper]]] = [
    (
        "grandmaster_d4",
        "Grandmaster-D4",
        "Depth-4 Simultaneous AB + Belief",
        lambda: HardcoreOpponentWrapper(
            "grandmaster_d4", "Grandmaster-D4", "Depth-4 AB + Belief", _voronoi_1ply_choose,
            depth_agent=IsolationMasterAgent(name="Grandmaster-D4", max_depth=4, memory=ExperienceMemory()),
        ),
    ),
    (
        "hardcore_ab3",
        "Hardcore-AB3",
        "Depth-3 Simultaneous AB Boss",
        lambda: HardcoreOpponentWrapper(
            "hardcore_ab3", "Hardcore-AB3", "Depth-3 AB Boss", _voronoi_1ply_choose,
            depth_agent=IsolationMasterAgent(name="Hardcore-AB3", max_depth=3, memory=ExperienceMemory()),
        ),
    ),
    (
        "voronoi_2ply",
        "Voronoi-2Ply",
        "2-Ply Worst-Case Minimax Territory",
        lambda: HardcoreOpponentWrapper("voronoi_2ply", "Voronoi-2Ply", "2-Ply Minimax Voronoi", _voronoi_2ply_choose),
    ),
    (
        "voronoi_1ply",
        "Voronoi-1Ply",
        "Territory + Center Control",
        lambda: HardcoreOpponentWrapper("voronoi_1ply", "Voronoi-1Ply", "Territory + Center", _voronoi_1ply_choose),
    ),
    (
        "bomb_trapper",
        "Bomb-Trapper",
        "Exact Escape-Verified Bomb Sniper",
        lambda: HardcoreOpponentWrapper("bomb_trapper", "Bomb-Trapper", "Exact Bomb Sniper", _bomb_trapper_choose),
    ),
    (
        "bomb_rusher",
        "Bomb-Rusher",
        "Center Pickup + cd=2 Ambusher",
        lambda: HardcoreOpponentWrapper("bomb_rusher", "Bomb-Rusher", "Center Rush + cd=2 Bomb", _bomb_rusher_choose),
    ),
    (
        "wall_breaker",
        "Wall-Breaker",
        "Chamber-Breach Bomb Tactician",
        lambda: HardcoreOpponentWrapper("wall_breaker", "Wall-Breaker", "Chamber-Breach Blaster", _wall_breaker_choose),
    ),
    (
        "bridge_cutter",
        "Bridge-Cutter",
        "Portal & Territory Partitioner",
        lambda: HardcoreOpponentWrapper("bridge_cutter", "Bridge-Cutter", "Chokepoint Partitioner", _bridge_cutter_choose),
    ),
    (
        "hunter_stalker",
        "Hunter-Stalker",
        "Close-Range Cutoff Chaser",
        lambda: HardcoreOpponentWrapper("hunter_stalker", "Hunter-Stalker", "Aggressive Cutoff Chaser", _hunter_stalker_choose),
    ),
    (
        "center_fortress",
        "Center-Lock",
        "5x5 Core Diamond Controller",
        lambda: HardcoreOpponentWrapper("center_fortress", "Center-Lock", "Core Diamond Denial", _center_fortress_choose),
    ),
    (
        "fog_ghost",
        "Fog-Ghost",
        "Stealth Out-of-Sight Expander",
        lambda: HardcoreOpponentWrapper("fog_ghost", "Fog-Ghost", "Fog Stealth Expander", _fog_ghost_choose),
    ),
    (
        "floodfill_pro",
        "FloodFill-Pro",
        "2-Ply Leaf-Pruned Chamber Solver",
        lambda: HardcoreOpponentWrapper("floodfill_pro", "FloodFill-Pro", "Endgame Capacity Solver", _floodfill_pro_choose),
    ),
    (
        "edge_python",
        "Edge-Python",
        "Wall-Hugging Serpentine Coil",
        lambda: HardcoreOpponentWrapper("edge_python", "Edge-Python", "Perimeter Serpentine Coil", _edge_python_choose),
    ),
    (
        "split_parity",
        "Parity-Pro",
        "Checkerboard Parity + Split Space",
        lambda: HardcoreOpponentWrapper("split_parity", "Parity-Pro", "Checkerboard Parity Control", _parity_controller_choose),
    ),
    (
        "greedy_mob2",
        "Greedy-Mob2",
        "2-Ply Mobility Lookahead",
        lambda: HardcoreOpponentWrapper("greedy_mob2", "Greedy-Mob2", "2-Ply Mobility Sweeper", _greedy_mob2_choose),
    ),
    (
        "mc_rollout",
        "MC-Rollout-Pro",
        "Guided 10-Ply Monte Carlo",
        lambda: HardcoreOpponentWrapper("mc_rollout", "MC-Rollout-Pro", "10-Ply MC Rollout", _mc_rollout_choose),
    ),
]

OPPONENT_REGISTRY: dict[str, tuple[str, str, Callable[[], HardcoreOpponentWrapper]]] = {
    key: (label, style, factory) for key, label, style, factory in OPPONENT_SPECS
}

# Backward-compatible aliases for web_arena presets & API keys
OPPONENT_ALIASES: dict[str, str] = {
    "champion": "hardcore_ab3",
    "elite8": "voronoi_2ply",
    "sparring": "bomb_trapper",
    "mcts": "mc_rollout",
    "greedy": "greedy_mob2",
    "random": "edge_python",
}


def make_isolation_opponent(kind: str) -> HardcoreOpponentWrapper:
    resolved = OPPONENT_ALIASES.get(kind, kind)
    if resolved in OPPONENT_REGISTRY:
        return OPPONENT_REGISTRY[resolved][2]()
    return OPPONENT_REGISTRY["voronoi_1ply"][2]()
