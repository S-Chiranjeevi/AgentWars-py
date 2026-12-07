"""Drop-in SDK adapter for AgentWars 2026 competition day.

Supports:
- Per-match isolated `MatchSession` routing for concurrent championship matches
- Bidirectional Isolation Arena & generic grid action codec
- Hard-timeout watchdog + safe non-suicidal fallback
- Secret redaction and JSONL match logging
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    CENTER_CELL,
    COLS,
    N_CELLS,
    NEIGHBOR_MASKS,
    ROWS,
    VIEW_MASKS,
    IsolationArenaState,
    IsolationObservation,
    chebyshev_dist,
    decode_isolation_action,
    rc_cell,
)

logger = logging.getLogger("agentwars.sdk")

_DEFAULT_MATCH_ID = "__default__"
_SENSITIVE_KEYS = {
    "token",
    "access_token",
    "api_token",
    "api_key",
    "secret",
    "password",
    "authorization",
    "credential",
}
_DIR_ALIASES: dict[str, str] = {
    "UP": "N",
    "NORTH": "N",
    "DOWN": "S",
    "SOUTH": "S",
    "LEFT": "W",
    "WEST": "W",
    "RIGHT": "E",
    "EAST": "E",
    "UP_LEFT": "NW",
    "UP-LEFT": "NW",
    "UP_RIGHT": "NE",
    "UP-RIGHT": "NE",
    "DOWN_LEFT": "SW",
    "DOWN-LEFT": "SW",
    "DOWN_RIGHT": "SE",
    "DOWN-RIGHT": "SE",
}


def _redact_sensitive(value: Any, depth: int = 0) -> Any:
    """Copy SDK payloads while removing credential-like fields before logging."""
    if depth >= 12:
        return "<maximum nesting reached>"
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, dict):
        redacted = {}
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in _SENSITIVE_KEYS or any(
                marker in normalized
                for marker in ("api_key", "token", "password", "secret", "authorization")
            ):
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_sensitive(child, depth + 1)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_sensitive(item, depth + 1) for item in value[:10000]]
    return value


def _decode_external_action(ext_action: Any, rows: int, cols: int) -> Any:
    """Decode external SDK action ((r, c), {'row': r, 'col': c}, 'a1', 'r,c', 'pass') to internal."""
    if isinstance(ext_action, int) and not isinstance(ext_action, bool):
        return ext_action
    if isinstance(ext_action, (tuple, list)) and len(ext_action) == 2:
        r, c = ext_action
        if isinstance(r, int) and isinstance(c, int) and cols > 0 and 0 <= r < rows and 0 <= c < cols:
            return r * cols + c
    if isinstance(ext_action, dict):
        r = ext_action.get("row", ext_action.get("r", ext_action.get("y")))
        c = ext_action.get("col", ext_action.get("c", ext_action.get("x")))
        if isinstance(r, int) and isinstance(c, int) and cols > 0 and 0 <= r < rows and 0 <= c < cols:
            return r * cols + c
    if isinstance(ext_action, str):
        s = ext_action.strip().lower()
        if s in ("pass", "-1", "none"):
            return -1
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return int(s)
        for sep in (",", " "):
            if sep in s:
                parts = [p.strip() for p in s.split(sep) if p.strip()]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    r, c = int(parts[0]), int(parts[1])
                    if cols > 0 and 0 <= r < rows and 0 <= c < cols:
                        return r * cols + c
        if len(s) >= 2 and "a" <= s[0] <= "z" and s[1:].isdigit():
            c = ord(s[0]) - ord("a")
            r = int(s[1:]) - 1
            if cols > 0 and 0 <= r < rows and 0 <= c < cols:
                return r * cols + c
    return ext_action


def _normalize_isolation_ext_action(ext_action: Any, my_pos: int) -> tuple[str, int]:
    """Decode any Isolation Arena external action format to canonical ('move', idx) or ('bomb', cd)."""
    if isinstance(ext_action, str):
        upper = ext_action.strip().upper()
        if upper in _DIR_ALIASES:
            ext_action = _DIR_ALIASES[upper]
    elif isinstance(ext_action, dict):
        act_type = str(ext_action.get("type", ext_action.get("action", ""))).lower()
        if "bomb" in _ext_type_str(ext_action):
            cd = ext_action.get("countdown", ext_action.get("turns", ext_action.get("bomb", 3)))
            return ("bomb", int(cd))
        if "to" in ext_action and isinstance(ext_action["to"], dict):
            to_obj = ext_action["to"]
            r = to_obj.get("row", to_obj.get("r", to_obj.get("y")))
            c = to_obj.get("col", to_obj.get("c", to_obj.get("x")))
            if r is not None and c is not None:
                return ("move", int(r) * COLS + int(c))
        d = ext_action.get("dir", ext_action.get("direction"))
        if isinstance(d, str) and d.strip().upper() in _DIR_ALIASES:
            ext_action = _DIR_ALIASES[d.strip().upper()]
        elif act_type == "move" and "cell" in ext_action:
            return ("move", int(ext_action["cell"]))
    elif isinstance(ext_action, (tuple, list)) and len(ext_action) == 2:
        k, v = ext_action
        if k == "move" and isinstance(v, (tuple, list)) and len(v) == 2:
            return ("move", int(v[0]) * COLS + int(v[1]))
    return decode_isolation_action(ext_action, my_pos)


def _ext_type_str(ext_action: dict[Any, Any]) -> str:
    act = str(ext_action.get("type", ext_action.get("action", ""))).lower()
    if "bomb" in act or "bomb" in ext_action or "countdown" in ext_action:
        return "bomb"
    return act


def _build_action_codec(
    state: GameState, valid_actions: list[Any]
) -> tuple[list[Any], dict[Any, Any], dict[Any, Any]]:
    """Map external valid_actions <-> internal state actions when formats differ."""
    if isinstance(state, IsolationArenaState):
        my_pos = state.pos_a if state.current_player() == 1 else state.pos_b
        internal_valid: list[Any] = []
        int_to_ext: dict[Any, Any] = {}
        ext_to_int: dict[Any, Any] = {}
        for idx, ext_act in enumerate(valid_actions):
            try:
                dec = _normalize_isolation_ext_action(ext_act, my_pos)
            except Exception:
                dec = ext_act
            if isinstance(dec, tuple) and dec not in int_to_ext:
                internal_valid.append(dec)
                int_to_ext[dec] = ext_act
            elif not isinstance(dec, tuple):
                internal_valid.append(dec)
                try:
                    int_to_ext[dec] = ext_act
                except TypeError:
                    pass
            try:
                ext_to_int[ext_act] = dec
            except TypeError:
                ext_to_int[idx] = dec
        return internal_valid, int_to_ext, ext_to_int

    legal = state.legal_actions()
    if legal:
        try:
            legal_set = set(legal)
            if all(a in legal_set for a in valid_actions):
                identity = {a: a for a in valid_actions}
                return list(valid_actions), identity, identity
        except TypeError:
            pass

    rows = getattr(state, "rows", getattr(state, "size", 0))
    cols = getattr(state, "cols", getattr(state, "size", 0))
    internal_valid = []
    int_to_ext = {}
    ext_to_int = {}

    for idx, ext_act in enumerate(valid_actions):
        dec = _decode_external_action(ext_act, rows, cols)
        if dec not in int_to_ext:
            internal_valid.append(dec)
            int_to_ext[dec] = ext_act
        try:
            ext_to_int[ext_act] = dec
        except TypeError:
            ext_to_int[idx] = dec

    return internal_valid, int_to_ext, ext_to_int


def _is_isolation_payload(raw_state: Any, state: Optional[GameState] = None) -> bool:
    if isinstance(state, IsolationArenaState) or isinstance(raw_state, IsolationObservation):
        return True
    if isinstance(raw_state, dict):
        return any(
            k in raw_state
            for k in (
                "my_pos",
                "self_pos",
                "obstacles",
                "fixed_obstacles",
                "trails",
                "bomb_pickup_pos",
                "oppStart",
                "hasBomb",
                "pickup",
            )
        )
    return False


def _extract_raw_cell(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int) and 0 <= val < N_CELLS:
        return val
    if isinstance(val, (list, tuple)) and len(val) == 2:
        r, c = int(val[0]), int(val[1])
        if 0 <= r < ROWS and 0 <= c < COLS:
            return r * COLS + c
    if isinstance(val, dict):
        r = val.get("row", val.get("r", val.get("y")))
        c = val.get("col", val.get("c", val.get("x")))
        if r is not None and c is not None:
            ri, ci = int(r), int(c)
            if 0 <= ri < ROWS and 0 <= ci < COLS:
                return ri * COLS + ci
    return None


def _build_isolation_obs_from_raw(
    raw_state: Any,
    state: IsolationArenaState,
    session: "MatchSession",
) -> IsolationObservation:
    """Construct an accurate fog-of-war IsolationObservation from raw payload + parsed state."""
    if isinstance(raw_state, IsolationObservation):
        if session.opp_start_pos is None:
            session.opp_start_pos = raw_state.opp_start_pos
        return raw_state

    my_player = state.current_player()
    my_pos = state.pos_a if my_player == 1 else state.pos_b
    v_mask = VIEW_MASKS[my_pos]

    raw_opp_visible: Optional[int] = None
    opp_start_pos = session.opp_start_pos
    if isinstance(raw_state, dict):
        raw_opp_visible = _extract_raw_cell(
            raw_state.get("opp_pos", raw_state.get("opp", raw_state.get("opponent_pos")))
        )
        if raw_opp_visible is None:
            grid = raw_state.get("board", raw_state.get("grid", raw_state.get("view")))
            if isinstance(grid, list) and len(grid) == ROWS:
                opp_markers = ("B", "opp", -1) if my_player == 1 else ("A", "opp", -1)
                for r in range(ROWS):
                    row = grid[r]
                    if isinstance(row, list) and len(row) == COLS:
                        for c in range(COLS):
                            if row[c] in opp_markers:
                                raw_opp_visible = r * COLS + c
                                break
        if opp_start_pos is None:
            explicit_start = _extract_raw_cell(raw_state.get("opp_start_pos", raw_state.get("oppStart")))
            if explicit_start is not None:
                opp_start_pos = explicit_start
            elif state.turn <= 1 and raw_opp_visible is not None:
                opp_start_pos = raw_opp_visible

    if opp_start_pos is None:
        opp_start_pos = rc_cell(4, 5) if my_player == 1 else rc_cell(4, 3)
    if session.opp_start_pos is None:
        session.opp_start_pos = opp_start_pos

    if raw_opp_visible is not None and (state.turn <= 1 or (v_mask & (1 << raw_opp_visible))):
        obs_opp_pos: Optional[int] = raw_opp_visible
    else:
        obs_opp_pos = None

    my_cd = (
        (state.placed_bomb_blast_turn - state.placed_bomb_placed_turn)
        if (state.placed_bomb_cell >= 0 and state.placed_bomb_placed_turn >= 0 and state.placed_bomb_blast_turn >= 0)
        else None
    )
    return IsolationObservation(
        turn=state.turn,
        my_player=my_player,
        my_pos=my_pos,
        opp_pos=obs_opp_pos,
        obstacles=state.obstacles,
        visible_mask=v_mask,
        visible_trails=state.trails & v_mask,
        bomb_pickup_pos=CENTER_CELL if state.bomb_pickup_active else None,
        bomb_owner=state.bomb_owner,
        i_have_bomb=(state.bomb_owner == my_player),
        placed_bomb_cell=state.placed_bomb_cell if state.placed_bomb_cell >= 0 else None,
        placed_bomb_placed_turn=(
            state.placed_bomb_placed_turn if state.placed_bomb_cell >= 0 else None
        ),
        my_bomb_countdown=my_cd,
        opp_start_pos=opp_start_pos,
        winner=state._winner,
    )


def _select_safe_fallback(
    raw_state: Any,
    valid_actions: list[Any],
    state: Optional[GameState] = None,
) -> Any:
    """Select a safe valid fallback move (<0.2ms), preferring high-mobility Isolation moves."""
    if not valid_actions:
        return None
    if not _is_isolation_payload(raw_state, state):
        return valid_actions[0]

    my_pos = CENTER_CELL
    blocked = 0
    if isinstance(state, IsolationArenaState):
        my_pos = state.pos_a if state.current_player() == 1 else state.pos_b
        opp_pos = state.pos_b if state.current_player() == 1 else state.pos_a
        pb = (1 << state.placed_bomb_cell) if state.placed_bomb_cell >= 0 else 0
        blocked = state.obstacles | state.trails | (1 << opp_pos) | pb
    elif isinstance(raw_state, IsolationObservation):
        my_pos = raw_state.my_pos
        pb = (1 << raw_state.placed_bomb_cell) if raw_state.placed_bomb_cell is not None else 0
        blocked = raw_state.obstacles | raw_state.visible_trails | pb
    elif isinstance(raw_state, dict):
        pos = _extract_raw_cell(
            raw_state.get("my_pos", raw_state.get("pos", raw_state.get("self_pos", raw_state.get("position"))))
        )
        if pos is not None:
            my_pos = pos

    passable = ALL_CELLS_MASK & ~blocked
    best_ext = valid_actions[0]
    best_score = (-1, -1, -999)
    for ext_act in valid_actions:
        try:
            kind, val = _normalize_isolation_ext_action(ext_act, my_pos)
        except Exception:
            continue
        if kind == "move":
            deg = (NEIGHBOR_MASKS[val] & passable & ~(1 << my_pos)).bit_count()
            score = (1, deg, -chebyshev_dist(val, CENTER_CELL))
        else:
            score = (0, 0, -val)
        if score > best_score:
            best_score = score
            best_ext = ext_act
    return best_ext


@dataclass
class MatchSession:
    """Per-match isolated execution, belief memory, and JSONL telemetry container."""

    match_id: str
    my_player: int
    agent: BaseAgent
    history: list[tuple[Hashable, Any, int]] = field(default_factory=list)
    turn_logs: list[dict[str, Any]] = field(default_factory=list)
    last_match_log_path: Optional[Path] = None
    opp_start_pos: Optional[int] = None
    executor: concurrent.futures.ThreadPoolExecutor = field(
        default_factory=lambda: concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="agentwars-play"
        )
    )
    busy_lock: threading.Lock = field(default_factory=threading.Lock)


class CompetitionRunner:
    """Crash-proof wrapper around any BaseAgent with per-match concurrency isolation."""

    def __init__(
        self,
        parser: Callable[[Any], GameState],
        agent: Optional[BaseAgent] = None,
        memory_path: str = "data/live_memory.json",
        time_limit: float = 3.4,
        hard_timeout_slack: float = 0.25,
        my_player: int = 1,
        match_log_dir: Optional[str | Path] = "data/match_logs",
        agent_factory: Optional[Callable[[], BaseAgent]] = None,
    ) -> None:
        self.parser = parser
        agent_mem = getattr(agent, "memory", None) if agent is not None else None
        self.memory = (
            agent_mem
            if isinstance(agent_mem, ExperienceMemory)
            else ExperienceMemory(memory_path)
        )
        self.agent_factory = agent_factory
        if agent is not None:
            self.agent = agent
        elif agent_factory is not None:
            self.agent = agent_factory()
        else:
            self.agent = HybridPortfolioAgent(memory=self.memory)

        self.time_limit = time_limit
        self.hard_timeout_slack = hard_timeout_slack
        self.my_player = my_player
        self.match_log_dir = Path(match_log_dir) if match_log_dir is not None else None
        self.last_match_log_path: Optional[Path] = None
        self._sessions_lock = threading.RLock()
        self._sessions: dict[str, MatchSession] = {
            _DEFAULT_MATCH_ID: MatchSession(
                match_id=_DEFAULT_MATCH_ID,
                my_player=my_player,
                agent=self.agent,
            )
        }
        # Legacy aliases kept synced with the default session for backward compatibility
        self._history: list[tuple[Hashable, Any, int]] = self._sessions[_DEFAULT_MATCH_ID].history
        self._turn_logs: list[dict[str, Any]] = self._sessions[_DEFAULT_MATCH_ID].turn_logs

    def _resolve_match_id(self, match_id: Optional[str], raw_state: Any = None) -> str:
        if match_id is not None and str(match_id).strip():
            return str(match_id)
        if isinstance(raw_state, dict):
            raw_mid = raw_state.get("match_id", raw_state.get("game_id"))
            if raw_mid is not None and str(raw_mid).strip():
                return str(raw_mid)
        return _DEFAULT_MATCH_ID

    def _create_session_agent(self, match_id: str) -> BaseAgent:
        if match_id == _DEFAULT_MATCH_ID:
            return self.agent
        if self.agent_factory is not None:
            return self.agent_factory()
        if hasattr(self.agent, "belief") or type(self.agent).__name__ == "IsolationMasterAgent":
            return type(self.agent)(name=getattr(self.agent, "name", "IsolationMaster"))
        return self.agent

    def _get_or_create_session(
        self, match_id: Optional[str] = None, raw_state: Any = None
    ) -> MatchSession:
        resolved = self._resolve_match_id(match_id, raw_state)
        with self._sessions_lock:
            session = self._sessions.get(resolved)
            if session is None:
                session = MatchSession(
                    match_id=resolved,
                    my_player=self.my_player,
                    agent=self._create_session_agent(resolved),
                )
                self._sessions[resolved] = session
            elif resolved == _DEFAULT_MATCH_ID and session.agent is not self.agent:
                session.agent = self.agent
            return session

    def active_match_ids(self) -> list[str]:
        with self._sessions_lock:
            return [mid for mid in self._sessions if mid != _DEFAULT_MATCH_ID]

    def reset_match(self, my_player: int = 1, match_id: Optional[str] = None) -> None:
        resolved = self._resolve_match_id(match_id)
        with self._sessions_lock:
            session = self._get_or_create_session(resolved)
            session.my_player = my_player
            session.history.clear()
            session.turn_logs.clear()
            session.opp_start_pos = None
            if hasattr(session.agent, "reset"):
                try:
                    session.agent.reset()
                except Exception as exc:
                    logger.debug("Agent reset failed for match=%s: %s", resolved, exc)
            if hasattr(session.agent, "choose_action_from_obs"):
                try:
                    warm_obs = IsolationObservation(
                        turn=1,
                        my_player=my_player,
                        my_pos=rc_cell(4, 3) if my_player == 1 else rc_cell(4, 5),
                        opp_pos=rc_cell(4, 5) if my_player == 1 else rc_cell(4, 3),
                    )
                    session.agent.choose_action_from_obs(warm_obs, time_limit=0.005)
                    if hasattr(session.agent, "reset"):
                        session.agent.reset()
                except Exception:
                    pass
            if resolved == _DEFAULT_MATCH_ID:
                self.my_player = my_player
        logger.info("Match reset | match_id=%s | my_player=%s", resolved, my_player)

    def _compute_turn_budget(self, valid_actions: list[Any]) -> float:
        """Allocate adaptive per-turn search budget based on branching factor."""
        n_actions = len(valid_actions)
        if n_actions <= 1:
            return 0.0
        if n_actions == 2:
            return min(self.time_limit, max(0.05, self.time_limit * 0.4))
        if n_actions <= 4:
            return min(self.time_limit, max(0.05, self.time_limit * 0.7))
        return self.time_limit

    def _record_turn_log(
        self,
        session: MatchSession,
        raw_state: Any,
        valid_actions: list[Any],
        action: Any,
        player: int,
        elapsed_ms: float,
    ) -> None:
        entry: dict[str, Any] = {
            "state": _redact_sensitive(raw_state),
            "raw_state": _redact_sensitive(raw_state),
            "valid_actions": _redact_sensitive(list(valid_actions)),
            "action": action,
            "player": player,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        if session.match_id != _DEFAULT_MATCH_ID:
            entry["match_id"] = session.match_id
        session.turn_logs.append(entry)

    def _decide(
        self,
        session: MatchSession,
        raw_state: Any,
        valid_actions: list[Any],
        turn_budget: float,
    ) -> tuple[Any, Any, Optional[Hashable], int, GameState]:
        try:
            state = self.parser(raw_state)
            internal_valid, int_to_ext, _ = _build_action_codec(state, valid_actions)

            if isinstance(state, IsolationArenaState) and hasattr(
                session.agent, "choose_action_from_obs"
            ):
                obs = _build_isolation_obs_from_raw(raw_state, state, session)
                internal_action = session.agent.choose_action_from_obs(  # type: ignore[attr-defined]
                    obs, valid_actions=internal_valid, time_limit=turn_budget
                )
            else:
                internal_action = session.agent.choose_action(
                    state, valid_actions=internal_valid, time_limit=turn_budget
                )

            external_action = int_to_ext.get(internal_action, valid_actions[0])
            return (
                external_action,
                internal_action,
                state.state_key(),
                state.current_player(),
                state,
            )
        finally:
            session.busy_lock.release()

    def play(
        self,
        raw_state: Any,
        valid_actions: list[Any],
        match_id: Optional[str] = None,
    ) -> Any:
        """Safe entry point to wire directly into the competition SDK's play()."""
        if not valid_actions:
            return None

        t0 = time.perf_counter()
        session = self._get_or_create_session(match_id, raw_state)
        fallback = _select_safe_fallback(raw_state, valid_actions)

        # Instant return on forced single-action turns (no search overhead)
        if len(valid_actions) == 1:
            player = session.my_player
            forced = valid_actions[0]
            try:
                state = self.parser(raw_state)
                player = state.current_player()
                session.history.append((state.state_key(), forced, player))
                if isinstance(state, IsolationArenaState) and hasattr(session.agent, "belief"):
                    obs = _build_isolation_obs_from_raw(raw_state, state, session)
                    session.agent.belief.update(obs)  # type: ignore[attr-defined]
            except Exception as exc:
                logger.debug("Parser skipped on forced single move: %s", exc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_turn_log(session, raw_state, valid_actions, forced, player, elapsed_ms)
            logger.info(
                "Turn complete (forced) | match_id=%s | move=%r | elapsed_ms=%.2f",
                session.match_id,
                forced,
                elapsed_ms,
            )
            return forced

        turn_budget = self._compute_turn_budget(valid_actions)

        if not session.busy_lock.acquire(blocking=False):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning(
                "Previous search still unwinding (match_id=%s); returning instant fallback=%r",
                session.match_id,
                fallback,
            )
            self._record_turn_log(
                session, raw_state, valid_actions, fallback, session.my_player, elapsed_ms
            )
            return fallback

        submitted = False
        try:
            future = session.executor.submit(
                self._decide, session, raw_state, valid_actions, turn_budget
            )
            submitted = True
            try:
                action, internal_action, state_key, player, parsed_state = future.result(
                    timeout=max(0.05, turn_budget + self.hard_timeout_slack)
                )
            except concurrent.futures.TimeoutError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.error(
                    "Hard timeout exceeded (match_id=%s, %.1f ms); returning fallback=%r",
                    session.match_id,
                    elapsed_ms,
                    fallback,
                )
                self._record_turn_log(
                    session, raw_state, valid_actions, fallback, session.my_player, elapsed_ms
                )
                return fallback

            if action not in valid_actions:
                safe = _select_safe_fallback(raw_state, valid_actions, parsed_state)
                logger.warning(
                    "Agent returned invalid action %r (valid=%r); falling back to %r",
                    action,
                    valid_actions,
                    safe,
                )
                action = safe
                internal_action = safe

            if state_key is not None:
                session.history.append((state_key, internal_action, player))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_turn_log(session, raw_state, valid_actions, action, player, elapsed_ms)
            logger.info(
                "Turn complete | match_id=%s | move=%r | elapsed_ms=%.2f | budget_s=%.2f",
                session.match_id,
                action,
                elapsed_ms,
                turn_budget,
            )
            return action
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.exception(
                "Error in play() (match_id=%s) after %.1f ms; returning fallback=%r: %s",
                session.match_id,
                elapsed_ms,
                fallback,
                exc,
            )
            self._record_turn_log(
                session, raw_state, valid_actions, fallback, session.my_player, elapsed_ms
            )
            return fallback
        finally:
            if not submitted:
                session.busy_lock.release()

    def _write_match_log(self, session: MatchSession, winner: Optional[int]) -> Optional[Path]:
        if self.match_log_dir is None or not session.turn_logs:
            return None
        try:
            self.match_log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            suffix = ""
            if session.match_id != _DEFAULT_MATCH_ID:
                safe_mid = "".join(
                    ch if (ch.isalnum() or ch in ("-", "_")) else "_"
                    for ch in session.match_id
                )[:48]
                suffix = f"_{safe_mid}"
            log_path = self.match_log_dir / f"{ts}{suffix}.jsonl"
            payload: dict[str, Any] = {
                "my_player": session.my_player,
                "winner": winner,
                "turns": [{**turn, "winner": winner} for turn in session.turn_logs],
            }
            if session.match_id != _DEFAULT_MATCH_ID:
                payload["match_id"] = session.match_id
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, default=str) + "\n")
            session.last_match_log_path = log_path
            self.last_match_log_path = log_path
            return log_path
        except Exception as exc:
            logger.warning("Failed to write match log: %s", exc)
            return None

    def finish_match(
        self, winner: Optional[int], match_id: Optional[str] = None
    ) -> Optional[Path]:
        """Call at match end so the agent learns from wins/losses, logs JSONL, and cleans up."""
        resolved = self._resolve_match_id(match_id)
        with self._sessions_lock:
            session = self._sessions.get(resolved)
        if session is None:
            return None

        if session.history:
            session.agent.on_game_end(session.history, winner, session.my_player)
            logger.info(
                "Match finished | match_id=%s | winner=%s | my_player=%s | moves_recorded=%d",
                resolved,
                winner,
                session.my_player,
                len(session.history),
            )
        log_path = self._write_match_log(session, winner)
        if log_path is not None:
            logger.info("Match log saved | match_id=%s | path=%s", resolved, log_path)
        session.history.clear()
        session.turn_logs.clear()
        session.opp_start_pos = None

        if resolved != _DEFAULT_MATCH_ID:
            with self._sessions_lock:
                popped = self._sessions.pop(resolved, None)
            if popped is not None:
                popped.executor.shutdown(wait=False)
        return log_path

    def close(self) -> None:
        with self._sessions_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.executor.shutdown(wait=False)
