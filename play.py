"""Official AgentWars 2026 Isolation Arena competition entry point.

Bridges the official WebSocket SDK (`client/`) to our championship
`IsolationMasterAgent` (Bayesian belief tracker + iterative-deepening simultaneous
search + exact DFS bomb escape/trap solver + ExperienceMemory).

Usage:
    TEAM_TOKEN=<your-team-token> SERVER_URL=ws://<host>:8080/ws/agent python play.py
    python -m client.profile --matches 5 --server ws://localhost:8080/ws/agent
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Optional

from agentwars.agents.isolation_agent import (
    IsolationMasterAgent,
    canonical_local_pattern,
)
from agentwars.core.memory import ActionStats, ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BOMB_COUNTDOWNS,
    CENTER_CELL,
    COLS,
    DELTA_TO_DIR_NAME,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    Action as InternalAction,
    IsolationObservation,
)
from client import (
    DIR_DELTAS,
    Action,
    Direction,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)

REPO_ROOT = Path(__file__).resolve().parent
LIVE_MEMORY_PATH = REPO_ROOT / "data" / "live_memory.json"
LIVE_MATCHES_DIR = REPO_ROOT / "data" / "live_matches"
ISOLATION_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"


def _init_tournament_memory() -> ExperienceMemory:
    mem = ExperienceMemory(str(LIVE_MEMORY_PATH))
    if not LIVE_MEMORY_PATH.exists() and ISOLATION_BOOK_PATH.exists():
        mem.load(str(ISOLATION_BOOK_PATH))
    _train_unseen_replay_actions(mem)
    return mem


def _record_replayed_outcome(
    memory: ExperienceMemory,
    state_key: Any,
    action: Any,
    winner: Optional[int],
    player: int,
    move_index: int,
    total_moves: int,
) -> None:
    """Apply one previously unrecorded replay action using normal memory weights."""
    c_key, c_action = memory.canonicalize(state_key, action)
    state_map = memory._table.setdefault(memory._k(c_key), {})
    stats = state_map.setdefault(memory._a(c_action), ActionStats())

    if winner == player:
        stats.wins += 1
        stats.penalty = max(0.0, stats.penalty * 0.4)
        if move_index < 4:
            opening_weight = (4 - move_index) / 4.0
            delta = 5.0 * opening_weight if stats.losses == 0 else 2.0 * opening_weight
            stats.opening_bonus = min(50.0, stats.opening_bonus + delta)
    elif winner == 0 or winner is None:
        stats.draws += 1
    else:
        stats.losses += 1
        recency_weight = (move_index + 1) / max(1, total_moves)
        stats.penalty += 20.0 * (recency_weight ** 2)
        if move_index == total_moves - 1:
            stats.penalty += 25.0
        if move_index < 3 and stats.losses >= 2 and stats.win_rate() < 0.35:
            stats.penalty += 10.0
        stats.opening_bonus = max(0.0, stats.opening_bonus * 0.5)


def _train_unseen_replay_actions(memory: ExperienceMemory) -> int:
    """Recover decisions omitted by older forced-move and tactical-bomb fast paths."""
    if not LIVE_MATCHES_DIR.is_dir():
        return 0

    # Decide which records are missing against a snapshot before adding anything,
    # so repeated local patterns across these replays are all counted once.
    missing: list[tuple[Any, Any, Optional[int], int, int, int]] = []
    for path in sorted(LIVE_MATCHES_DIR.glob("*.json")):
        try:
            match = json.loads(path.read_text(encoding="utf-8"))
            player = int(match.get("my_player", 1))
            winner = match.get("winner")
            winner = int(winner) if winner is not None else None
            turns = match.get("turns", [])
            if not isinstance(turns, list):
                continue
            for index, turn in enumerate(turns):
                if not isinstance(turn, dict):
                    continue
                state = turn.get("state", {})
                if not isinstance(state, dict):
                    continue
                pos = state.get("pos")
                internal = turn.get("internal_action")
                if (
                    not isinstance(pos, list)
                    or len(pos) != 2
                    or not isinstance(internal, list)
                    or len(internal) != 2
                ):
                    continue
                my_pos = int(pos[0]) * COLS + int(pos[1])
                opp = state.get("opp")
                if opp is not None and isinstance(opp, list) and len(opp) == 2:
                    opp_pos = int(opp[0]) * COLS + int(opp[1])
                elif int(turn.get("turn", 0)) == 1:
                    opp_pos = int(match.get("opp_start", -1))
                else:
                    opp_pos = None
                placed = state.get("placed")
                placed_pos = placed.get("pos") if isinstance(placed, dict) else None
                pb_cell = (
                    int(placed_pos[0]) * COLS + int(placed_pos[1])
                    if isinstance(placed_pos, list) and len(placed_pos) == 2
                    else -1
                )
                action = (str(internal[0]), int(internal[1]))
                known_trails = state.get("trails")
                trails_mask = 0
                if isinstance(known_trails, list):
                    for cell in known_trails:
                        if isinstance(cell, list) and len(cell) == 2:
                            row, col = int(cell[0]), int(cell[1])
                            if 0 <= row < 9 and 0 <= col < 9:
                                trails_mask |= 1 << (row * COLS + col)
                else:
                    trails_mask = int(state.get("trail_mask", 0))
                p_key, p_action = canonical_local_pattern(
                    my_pos,
                    int(state.get("obstacle_mask", 0)),
                    trails_mask,
                    pb_cell,
                    opp_pos,
                    action,
                )
                c_key, c_action = memory.canonicalize(p_key, p_action)
                known = memory._table.get(memory._k(c_key), {}).get(memory._a(c_action))
                if known is None or known.visits == 0:
                    missing.append((p_key, p_action, winner, player, index, len(turns)))
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue

    for state_key, action, winner, player, index, total in missing:
        _record_replayed_outcome(memory, state_key, action, winner, player, index, total)
    if missing:
        memory.save(str(LIVE_MEMORY_PATH))
    return len(missing)


# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "memory": _init_tournament_memory(),
}


def _load_env_defaults() -> None:
    """Load `.env` if present and map AGENTWARS_* <-> TEAM_TOKEN / SERVER_URL aliases."""
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

    if not os.environ.get("TEAM_TOKEN") and os.environ.get("AGENTWARS_API_TOKEN"):
        tok = os.environ["AGENTWARS_API_TOKEN"].strip()
        if tok and tok != "your_team_api_token_here":
            os.environ["TEAM_TOKEN"] = tok
    if not os.environ.get("SERVER_URL") and os.environ.get("AGENTWARS_SERVER_URL"):
        url = os.environ["AGENTWARS_SERVER_URL"].strip()
        if url.startswith(("ws://", "wss://")):
            os.environ["SERVER_URL"] = url


def _coords_to_mask(coords: Iterable[tuple[int, int]]) -> int:
    mask = 0
    for r, c in coords:
        if 0 <= r < 9 and 0 <= c < 9:
            mask |= 1 << (r * COLS + c)
    return mask


def _compute_turn_budget(state: TurnState, turn_timeout_ms: int) -> float:
    """Derive a strike-safe search budget in seconds from `deadline_ms` and `turn_timeout_ms`."""
    timeout_s = max(0.2, turn_timeout_ms / 1000.0)
    d_ms = state.deadline_ms
    if d_ms > 1_000_000_000_000:
        # Epoch timestamp in milliseconds
        remaining_s = max(0.05, (d_ms - time.time() * 1000.0) / 1000.0)
    elif d_ms > 0:
        remaining_s = max(0.05, d_ms / 1000.0)
    else:
        remaining_s = timeout_s
    # Keep comfortable safety margin for WebSocket latency and OS jitter
    return max(0.04, min(2.0, min(timeout_s, remaining_s) * 0.70 - 0.12))


def _filtered_legal_dirs(state: TurnState) -> list[Direction]:
    """Legal compass directions excluding any tile occupied by a placed bomb."""
    legal = state.board.legal_moves()
    if state.placed is None:
        return legal
    placed_pos = state.placed.pos
    return [
        d for d in legal if state.board.simulate_move(d) != placed_pos
    ]


def _record_live_decision(
    state: TurnState,
    match_state: dict[str, Any],
    obs: IsolationObservation,
    internal_action: InternalAction,
    sdk_action: Action,
    legal_dirs: list[Direction],
    started: float,
    budget: float,
    route: str,
) -> None:
    """Keep a token-free, replayable decision snapshot for post-match review."""
    agent: Optional[IsolationMasterAgent] = match_state.get("agent")
    metrics = getattr(agent, "last_search", None)
    placed = state.placed
    match_state.setdefault("history", []).append(
        ((obs.turn, obs.my_pos, obs.visible_trails), internal_action, obs.my_player)
    )
    match_state.setdefault("live_turns", []).append(
        {
            "turn": int(state.t),
            "state": {
                "pos": list(state.pos),
                "opp": list(state.opp) if state.opp is not None else None,
                "opp_last_seen": (
                    list(state.board.opp_last_seen)
                    if state.board.opp_last_seen is not None
                    else None
                ),
                "trails": [list(p) for p in sorted(state.board.trails)],
                "visible_trails": [list(p) for p in sorted(state.trails)],
                "obstacles": [list(p) for p in sorted(state.board.obstacles)],
                "pickup": bool(state.pickup),
                "has_bomb": bool(state.has_bomb),
                "placed": (
                    {"pos": list(placed.pos), "pt": int(placed.pt), "cd": placed.cd}
                    if placed is not None
                    else None
                ),
                "strikes": int(state.strikes),
                "deadline_ms": int(state.deadline_ms),
                "visible_mask": int(obs.visible_mask),
                "obstacle_mask": int(obs.obstacles),
                "trail_mask": int(obs.visible_trails),
                "opp_start_pos": int(obs.opp_start_pos),
            },
            "legal_directions": list(legal_dirs),
            "internal_action": list(internal_action),
            "sdk_action": sdk_action.to_wire(state.t),
            "route": route,
            "budget_seconds": round(float(budget), 4),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "search": (
                {
                    "engine": metrics.engine,
                    "nodes": int(metrics.nodes),
                    "depth": int(metrics.completed_depth),
                    "iterations": int(metrics.iterations),
                    "elapsed_seconds": float(metrics.elapsed_seconds),
                }
                if metrics is not None
                else None
            ),
        }
    )


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return per-match isolated agent state."""
    memory = tournament_state.get("memory")
    agent = IsolationMasterAgent(
        name="IsolationMaster",
        max_depth=4,
        memory=memory if isinstance(memory, ExperienceMemory) else None,
    )
    my_player = 1 if start.you == "A" else -1
    opp_start_cell = start.opp_start[0] * COLS + start.opp_start[1]
    obstacles_mask = _coords_to_mask(start.obstacles)

    return {
        "match_id": start.match_id,
        "you": start.you,
        "my_player": my_player,
        "opp_start_cell": opp_start_cell,
        "obstacles_mask": obstacles_mask,
        "turn_timeout_ms": start.turn_timeout_ms,
        "max_strikes": start.max_strikes,
        "agent": agent,
        "history": [],
        "live_turns": [],
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    started = time.perf_counter()
    legal_dirs = _filtered_legal_dirs(state)
    if not legal_dirs:
        return move("N")

    my_r, my_c = state.pos
    my_pos = my_r * COLS + my_c

    agent = match_state["agent"]
    obs = _build_obs(state, match_state)

    dir_to_cell: dict[Direction, int] = {}
    cell_to_dir: dict[int, Direction] = {}
    valid_actions: list[InternalAction] = []
    for d in legal_dirs:
        dr, dc = DIR_DELTAS[d]
        target = (my_r + dr) * COLS + (my_c + dc)
        dir_to_cell[d] = target
        cell_to_dir[target] = d
        valid_actions.append(("move", target))

    if state.has_bomb and state.placed is None:
        for cd in BOMB_COUNTDOWNS:
            valid_actions.append(("bomb", cd))

    budget = _compute_turn_budget(state, int(match_state.get("turn_timeout_ms", 3000)))

    try:
        chosen = agent.choose_action_from_obs(
            obs, valid_actions=valid_actions, time_limit=budget
        )
        kind, val = chosen
        if kind == "bomb" and state.has_bomb and state.placed is None and val in BOMB_COUNTDOWNS:
            sdk_action = place_bomb(val)
            _record_live_decision(
                state, match_state, obs, chosen, sdk_action, legal_dirs, started, budget, "search"
            )
            return sdk_action
        if kind == "move" and val in cell_to_dir:
            sdk_action = move(cell_to_dir[val])
            _record_live_decision(
                state, match_state, obs, chosen, sdk_action, legal_dirs, started, budget, "search"
            )
            return sdk_action
        # Derive direction by delta if needed
        tr, tc = divmod(int(val), COLS)
        d_name = DELTA_TO_DIR_NAME.get((tr - my_r, tc - my_c))
        if d_name in legal_dirs:
            sdk_action = move(d_name)  # type: ignore[arg-type]
            fallback_internal: InternalAction = ("move", int(val))
            _record_live_decision(
                state,
                match_state,
                obs,
                fallback_internal,
                sdk_action,
                legal_dirs,
                started,
                budget,
                "search_result_normalized",
            )
            return sdk_action
    except Exception:
        pass

    # Safe high-mobility fallback
    passable = ALL_CELLS_MASK & ~(obs.obstacles | obs.visible_trails)
    best_dir = max(
        legal_dirs,
        key=lambda d: (NEIGHBOR_MASKS[dir_to_cell[d]] & passable).bit_count(),
    )
    sdk_action = move(best_dir)
    chosen_cell = dir_to_cell[best_dir]
    fallback_internal = ("move", chosen_cell)
    _record_live_decision(
        state,
        match_state,
        obs,
        fallback_internal,
        sdk_action,
        legal_dirs,
        started,
        budget,
        "high_mobility_fallback",
    )
    return sdk_action


def _build_obs(state: TurnState, match_state: dict[str, Any]) -> IsolationObservation:
    my_r, my_c = state.pos
    my_pos = my_r * COLS + my_c
    my_player = int(match_state["my_player"])

    # Update obstacle mask if server ever passes dynamic obstacles after blasts
    raw_obstacles = state.raw.get("obstacles") if isinstance(state.raw, dict) else None
    if isinstance(raw_obstacles, list):
        obstacles_mask = _coords_to_mask((int(p[0]), int(p[1])) for p in raw_obstacles)
        match_state["obstacles_mask"] = obstacles_mask
    else:
        obstacles_mask = int(match_state["obstacles_mask"])

    opp_pos = (state.opp[0] * COLS + state.opp[1]) if state.opp is not None else None
    visible_trails = _coords_to_mask(state.trails)
    v_mask = VIEW_MASKS[my_pos]

    pb_cell: Optional[int] = None
    pb_pt: Optional[int] = None
    pb_cd: Optional[int] = None
    if state.placed is not None:
        pb_cell = state.placed.pos[0] * COLS + state.placed.pos[1]
        pb_pt = state.placed.pt
        pb_cd = state.placed.cd

    return IsolationObservation(
        turn=state.t,
        my_player=my_player,
        my_pos=my_pos,
        opp_pos=opp_pos,
        obstacles=obstacles_mask,
        visible_mask=v_mask,
        visible_trails=visible_trails & v_mask,
        bomb_pickup_pos=CENTER_CELL if state.pickup else None,
        bomb_owner=(my_player if state.has_bomb else 0),
        i_have_bomb=state.has_bomb,
        placed_bomb_cell=pb_cell,
        placed_bomb_placed_turn=pb_pt,
        my_bomb_countdown=pb_cd,
        opp_start_pos=int(match_state["opp_start_cell"]),
        winner=None,
    )


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Persist learning & update W/D/L counters."""
    tournament_state["matches"] = tournament_state.get("matches", 0) + 1
    if end.is_draw:
        tournament_state["draws"] = tournament_state.get("draws", 0) + 1
        winner_int: Optional[int] = 0
    elif end.is_win:
        tournament_state["wins"] = tournament_state.get("wins", 0) + 1
        winner_int = int(match_state.get("my_player", 1))
    else:
        tournament_state["losses"] = tournament_state.get("losses", 0) + 1
        winner_int = -int(match_state.get("my_player", 1))

    agent: Optional[IsolationMasterAgent] = match_state.get("agent")
    history = match_state.get("history", [])
    live_turns = match_state.get("live_turns", [])
    if live_turns:
        try:
            LIVE_MATCHES_DIR.mkdir(parents=True, exist_ok=True)
            match_id = str(match_state.get("match_id", f"match_{int(time.time())}"))
            safe_match_id = "".join(
                char if char.isalnum() or char in "-_" else "_" for char in match_id
            )[:80] or f"match_{int(time.time())}"
            log_payload = {
                "match_id": match_id,
                "you": match_state.get("you"),
                "my_player": int(match_state.get("my_player", 1)),
                "winner": winner_int,
                "is_win": bool(end.is_win),
                "is_draw": bool(end.is_draw),
                "reason": getattr(end, "reason", None),
                "obstacles": int(match_state.get("obstacles_mask", 0)),
                "opp_start": int(match_state.get("opp_start_cell", 0)),
                "turns": live_turns,
            }
            (LIVE_MATCHES_DIR / f"{safe_match_id}.json").write_text(
                json.dumps(log_payload, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
    if agent is not None and (getattr(agent, "_match_history", None) or history):
        agent.on_game_end([], winner_int, int(match_state.get("my_player", 1)))
        mem = tournament_state.get("memory")
        if isinstance(mem, ExperienceMemory):
            try:
                mem.prune_memory(max_entries=50_000)
                mem.save(str(LIVE_MEMORY_PATH))
            except Exception:
                pass


if __name__ == "__main__":
    _load_env_defaults()
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
