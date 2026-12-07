"""Persistent experience memory for mistake avoidance and opening book."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional

SymmetryFn = Callable[[Hashable, Any], tuple[Hashable, Any]]


@dataclass
class ActionStats:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    penalty: float = 0.0
    opening_bonus: float = 0.0

    @property
    def visits(self) -> int:
        return self.wins + self.losses + self.draws

    def win_rate(self) -> float:
        total = self.visits
        if total == 0:
            return 0.5
        return (self.wins + 0.5 * self.draws) / total

    def wilson_lower_bound(self, z: float = 1.645) -> float:
        """Return the Wilson score lower confidence bound on win rate."""
        n = self.visits
        if n <= 0:
            return 0.0
        p = self.win_rate()
        z2 = z * z
        denom = 1.0 + z2 / n
        center = p + z2 / (2.0 * n)
        rad = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
        return max(0.0, (center - rad) / denom)

    def score_bias(self) -> float:
        """Return a bounded heuristic bias for winning lines and mistakes."""
        if self.visits == 0 and self.penalty == 0.0 and self.opening_bonus == 0.0:
            return 0.0
        wr = self.win_rate()
        raw = (
            (wr - 0.5) * min(self.visits, 10) * 2.0
            + self.opening_bonus
            - min(self.penalty * 0.2, 6.0)
        )
        return max(-10.0, min(10.0, raw))


def make_grid_symmetry_fn(
    rows: int,
    cols: int,
    action_mode: str = "cell",
) -> SymmetryFn:
    """Create a canonicalizer for 2D grid `(board, player)` state keys.

    - `action_mode="col"`: horizontal mirror symmetry (for Connect-K).
    - `action_mode="cell"`: full D4 symmetry when `rows == cols` (Tic-Tac-Toe,
      Othello), or 4-way reflection/180-deg symmetry when `rows != cols`.
    """
    if action_mode not in ("col", "cell"):
        raise ValueError(f"Unsupported action_mode: {action_mode!r}")

    expected_len = rows * cols

    def _transform_board(
        board: tuple[int, ...], mode: int
    ) -> tuple[tuple[int, ...], Callable[[Any], Any]]:
        # mode 0: identity
        if mode == 0:
            return board, lambda a: a
        # mode 1: horizontal flip
        if mode == 1:
            flipped = tuple(
                board[r * cols + (cols - 1 - c)]
                for r in range(rows)
                for c in range(cols)
            )
            if action_mode == "col":
                return flipped, lambda a: (cols - 1 - a) if isinstance(a, int) and 0 <= a < cols else a
            return flipped, lambda a: (
                (a // cols) * cols + (cols - 1 - (a % cols))
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        # mode 2: vertical flip (only valid for cell mode)
        if mode == 2:
            flipped = tuple(
                board[(rows - 1 - r) * cols + c]
                for r in range(rows)
                for c in range(cols)
            )
            return flipped, lambda a: (
                (rows - 1 - (a // cols)) * cols + (a % cols)
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        # mode 3: 180-deg rotation
        if mode == 3:
            rot = tuple(
                board[(rows - 1 - r) * cols + (cols - 1 - c)]
                for r in range(rows)
                for c in range(cols)
            )
            return rot, lambda a: (
                (rows - 1 - (a // cols)) * cols + (cols - 1 - (a % cols))
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        # Square-only D4 symmetries (modes 4..7)
        n = rows
        if mode == 4:  # 90-deg CW: (r, c) -> (c, n - 1 - r)
            rot = tuple(
                board[(n - 1 - c) * n + r]
                for r in range(n)
                for c in range(n)
            )
            return rot, lambda a: (
                (a % n) * n + (n - 1 - (a // n))
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        if mode == 5:  # 270-deg CW: (r, c) -> (n - 1 - c, r)
            rot = tuple(
                board[c * n + (n - 1 - r)]
                for r in range(n)
                for c in range(n)
            )
            return rot, lambda a: (
                (n - 1 - (a % n)) * n + (a // n)
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        if mode == 6:  # main diagonal transpose: (r, c) -> (c, r)
            trans = tuple(
                board[c * n + r]
                for r in range(n)
                for c in range(n)
            )
            return trans, lambda a: (
                (a % n) * n + (a // n)
                if isinstance(a, int) and 0 <= a < expected_len
                else a
            )
        # mode 7: anti-diagonal transpose: (r, c) -> (n - 1 - c, n - 1 - r)
        trans = tuple(
            board[(n - 1 - c) * n + (n - 1 - r)]
            for r in range(n)
            for c in range(n)
        )
        return trans, lambda a: (
            (n - 1 - (a % n)) * n + (n - 1 - (a // n))
            if isinstance(a, int) and 0 <= a < expected_len
            else a
        )

    if action_mode == "col":
        modes = (0, 1)
    elif rows == cols:
        modes = (0, 1, 2, 3, 4, 5, 6, 7)
    else:
        modes = (0, 1, 2, 3)

    def canonicalize_many(
        state_key: Hashable, actions: list[Any]
    ) -> tuple[Hashable, list[Any]]:
        # IsolationArenaState key:
        # (turn, pos_a, pos_b, trails, bomb_owner, pickup, bomb_cell,
        #  blast_turn, player).  It is intentionally handled here instead of
        # importing the game module: ExperienceMemory stays game-independent,
        # while 9x9 cell-mode books gain the same D4 folding as board games.
        if (
            action_mode == "cell"
            and rows == cols
            and isinstance(state_key, tuple)
            and len(state_key) == 9
            and isinstance(state_key[0], int)
            and isinstance(state_key[1], int)
            and isinstance(state_key[2], int)
            and isinstance(state_key[3], int)
            and 0 <= state_key[1] < expected_len
            and 0 <= state_key[2] < expected_len
            and state_key[4] in (-1, 0, 1)
            and isinstance(state_key[5], bool)
            and isinstance(state_key[6], int)
            and state_key[8] in (-1, 1)
        ):
            n = rows

            def map_cell(cell: int, mode: int) -> int:
                if not 0 <= cell < expected_len:
                    return cell
                r, c = divmod(cell, n)
                if mode == 0:
                    nr, nc = r, c
                elif mode == 1:
                    nr, nc = r, n - 1 - c
                elif mode == 2:
                    nr, nc = n - 1 - r, c
                elif mode == 3:
                    nr, nc = n - 1 - r, n - 1 - c
                elif mode == 4:
                    nr, nc = c, n - 1 - r
                elif mode == 5:
                    nr, nc = n - 1 - c, r
                elif mode == 6:
                    nr, nc = c, r
                else:
                    nr, nc = n - 1 - c, n - 1 - r
                return nr * n + nc

            def map_mask(mask: int, mode: int) -> int:
                mapped = 0
                remaining = mask
                while remaining:
                    bit = remaining & -remaining
                    mapped |= 1 << map_cell(bit.bit_length() - 1, mode)
                    remaining ^= bit
                return mapped

            def map_action(action: Any, mode: int) -> Any:
                if (
                    isinstance(action, tuple)
                    and len(action) == 2
                    and action[0] == "move"
                    and isinstance(action[1], int)
                ):
                    return ("move", map_cell(action[1], mode))
                return action

            candidates: list[tuple[Hashable, int]] = []
            for mode in modes:
                candidates.append((
                    (
                        state_key[0],
                        map_cell(state_key[1], mode),
                        map_cell(state_key[2], mode),
                        map_mask(state_key[3], mode),
                        *state_key[4:6],
                        map_cell(state_key[6], mode),
                        state_key[7],
                        state_key[8],
                    ),
                    mode,
                ))
            best_key = min(key for key, _ in candidates)
            best_modes = [mode for key, mode in candidates if key == best_key]
            canonical_actions = []
            for action in actions:
                mapped = [map_action(action, mode) for mode in best_modes]
                try:
                    canonical_actions.append(min(mapped))
                except TypeError:
                    canonical_actions.append(mapped[0])
            return best_key, canonical_actions

        # Support 9-tuple bitboard keys from LiveGameState:
        # (rows, cols, win_k, plus_bits, minus_bits, player, moves_played, last_move, consecutive_passes)
        if (
            isinstance(state_key, tuple)
            and len(state_key) == 9
            and state_key[0] == rows
            and state_key[1] == cols
            and isinstance(state_key[3], int)
            and isinstance(state_key[4], int)
        ):
            plus_bits = state_key[3]
            minus_bits = state_key[4]
            player = state_key[5]
            consecutive_passes = state_key[8]
            board = tuple(
                1 if (plus_bits >> idx) & 1 else (-1 if (minus_bits >> idx) & 1 else 0)
                for idx in range(expected_len)
            )
            rest: tuple[Any, ...] = (player, consecutive_passes)
        elif (
            isinstance(state_key, tuple)
            and len(state_key) >= 2
            and isinstance(state_key[0], tuple)
            and len(state_key[0]) == expected_len
        ):
            board = state_key[0]
            rest = state_key[1:]
        else:
            return state_key, list(actions)
        transforms: list[tuple[tuple[int, ...], Callable[[Any], Any]]] = []
        for mode in modes:
            t_board, map_act = _transform_board(board, mode)
            transforms.append((t_board, map_act))
        best_board = min(item[0] for item in transforms)
        best_maps = tuple(map_act for t_board, map_act in transforms if t_board == best_board)
        canonical_actions: list[Any] = []
        for action in actions:
            def _map_action(map_act: Callable[[Any], Any]) -> Any:
                if (
                    action_mode == "cell"
                    and isinstance(action, tuple)
                    and len(action) == 2
                    and action[0] == "move"
                    and isinstance(action[1], int)
                ):
                    return ("move", map_act(action[1]))
                return map_act(action)

            mapped = [_map_action(map_act) for map_act in best_maps]
            try:
                canonical_actions.append(min(mapped))
            except TypeError:
                canonical_actions.append(mapped[0])
        return (best_board, *rest), canonical_actions

    def canonicalize(state_key: Hashable, action: Any) -> tuple[Hashable, Any]:
        key, actions = canonicalize_many(state_key, [action])
        return key, actions[0]

    # Batch users (notably book lookup) can reuse transformed boards rather
    # than rebuilding each symmetry once for every legal action.
    setattr(canonicalize, "canonicalize_many", canonicalize_many)

    return canonicalize


class ExperienceMemory:
    """Stores canonical state-action outcomes to avoid repeating losing mistakes."""

    def __init__(
        self,
        filepath: Optional[str] = None,
        symmetry_fn: Optional[SymmetryFn] = None,
        board_shape: Optional[tuple[int, int]] = None,
        action_mode: str = "cell",
    ) -> None:
        self.filepath = filepath
        if symmetry_fn is not None:
            self.symmetry_fn: Optional[SymmetryFn] = symmetry_fn
        elif board_shape is not None:
            self.symmetry_fn = make_grid_symmetry_fn(
                board_shape[0], board_shape[1], action_mode=action_mode
            )
        else:
            self.symmetry_fn = None

        # Map: str(state_key) -> { str(action): ActionStats }
        self._table: dict[str, dict[str, ActionStats]] = {}
        if filepath and os.path.exists(filepath):
            self.load(filepath)

    @staticmethod
    def _k(state_key: Hashable) -> str:
        return repr(state_key)

    @staticmethod
    def _a(action: Any) -> str:
        return repr(action)

    def canonicalize(self, state_key: Hashable, action: Any) -> tuple[Hashable, Any]:
        if self.symmetry_fn is not None:
            return self.symmetry_fn(state_key, action)
        return state_key, action

    def get_bias(self, state_key: Hashable, action: Any) -> float:
        c_key, c_act = self.canonicalize(state_key, action)
        sk = self._k(c_key)
        ak = self._a(c_act)
        stats = self._table.get(sk, {}).get(ak)
        if stats is None:
            return 0.0
        return stats.score_bias()

    def is_known_mistake(
        self, state_key: Hashable, action: Any, threshold: float = 15.0
    ) -> bool:
        """Return True only when repeated losses or a heavy penalty indicate a blunder."""
        c_key, c_act = self.canonicalize(state_key, action)
        sk = self._k(c_key)
        ak = self._a(c_act)
        stats = self._table.get(sk, {}).get(ak)
        if stats is None:
            return False
        if stats.wins > 0 or stats.draws > 0:
            return False
        if stats.penalty >= threshold:
            return True
        if stats.losses >= 2 and stats.wins == 0:
            return True
        return False

    def suggest_book_move(
        self,
        state_key: Hashable,
        legal_actions: list[Any],
        min_visits: int = 3,
        min_win_rate: float = 0.55,
        z: float = 1.645,
    ) -> Optional[Any]:
        """Return a proven opening book move in <1ms using Wilson-bounded UCB, or None."""
        if not legal_actions:
            return None

        batch = getattr(self.symmetry_fn, "canonicalize_many", None) if self.symmetry_fn else None
        if batch is not None:
            c_key0, canonical_actions = batch(state_key, legal_actions)
        else:
            c_key0, _ = self.canonicalize(state_key, legal_actions[0])
            canonical_actions = [self.canonicalize(state_key, action)[1] for action in legal_actions]
        state_map = self._table.get(self._k(c_key0))
        if not state_map:
            return None

        total_visits = max(1, sum(st.visits for st in state_map.values()))
        log_total = math.log(total_visits)

        best_action: Optional[Any] = None
        best_score = -math.inf

        for act, c_act in zip(legal_actions, canonical_actions):
            stats = state_map.get(self._a(c_act))
            if stats is None:
                continue
            if stats.visits < min_visits:
                continue
            lb = stats.wilson_lower_bound(z=z)
            if lb < min_win_rate:
                continue
            if (
                stats.wins == 0
                and stats.draws == 0
                and (stats.penalty >= 15.0 or stats.losses >= 2)
            ) or (stats.losses >= 3 and stats.win_rate() < 0.25):
                continue

            ucb_score = (
                lb
                + 0.25 * math.sqrt(log_total / stats.visits)
                + stats.opening_bonus * 0.01
            )
            if ucb_score > best_score:
                best_score = ucb_score
                best_action = act

        return best_action

    def record_game(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        """Update stats from a completed game's [(state_key, action, player), ...]."""
        my_moves = [(sk, act) for (sk, act, pl) in history if pl == my_player]
        if not my_moves:
            return

        total_my_moves = len(my_moves)
        for idx, (sk, act) in enumerate(my_moves):
            c_key, c_act = self.canonicalize(sk, act)
            sk_s = self._k(c_key)
            ak_s = self._a(c_act)
            state_map = self._table.setdefault(sk_s, {})
            stats = state_map.setdefault(ak_s, ActionStats())

            if winner == my_player:
                stats.wins += 1
                stats.penalty = max(0.0, stats.penalty * 0.4)
                # Proven winning opening moves get an instant priority bonus
                if idx < 4:
                    opening_weight = (4 - idx) / 4.0
                    delta = 5.0 * opening_weight if stats.losses == 0 else 2.0 * opening_weight
                    stats.opening_bonus = min(50.0, stats.opening_bonus + delta)
            elif winner == 0 or winner is None:
                stats.draws += 1
            else:
                stats.losses += 1
                recency_weight = (idx + 1) / total_my_moves
                stats.penalty += 20.0 * (recency_weight ** 2)
                # Direct fatal blunder (last move before losing) gets an extra heavy penalty
                if idx == total_my_moves - 1:
                    stats.penalty += 25.0
                # Repeated opening trap penalty
                if idx < 3 and stats.losses >= 2 and stats.win_rate() < 0.35:
                    stats.penalty += 10.0
                stats.opening_bonus = max(0.0, stats.opening_bonus * 0.5)

        if self.filepath:
            self.save(self.filepath)

    def prune_memory(self, max_entries: int = 5000) -> int:
        """Keep at most `max_entries` highest-value state keys for fast load/save."""
        if max_entries <= 0:
            removed = len(self._table)
            self._table.clear()
            return removed

        if len(self._table) <= max_entries:
            return 0

        def _state_priority(actions: dict[str, ActionStats]) -> float:
            total_visits = sum(st.visits for st in actions.values())
            max_signal = max(
                (st.penalty + st.opening_bonus for st in actions.values()),
                default=0.0,
            )
            return total_visits * 10.0 + max_signal

        ranked = sorted(
            self._table.items(),
            key=lambda kv: _state_priority(kv[1]),
            reverse=True,
        )
        removed = len(self._table) - max_entries
        self._table = dict(ranked[:max_entries])
        return removed

    def save(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        if not target:
            return
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        serializable = {
            sk: {
                ak: {
                    "w": st.wins,
                    "l": st.losses,
                    "d": st.draws,
                    "p": round(st.penalty, 4),
                    **({"ob": round(st.opening_bonus, 4)} if st.opening_bonus > 0 else {}),
                }
                for ak, st in actions.items()
            }
            for sk, actions in self._table.items()
        }
        dir_name = os.path.dirname(os.path.abspath(target))
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(serializable, f, separators=(",", ":"))
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        if not target or not os.path.exists(target):
            return
        with open(target, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self._table = {
            sk: {
                ak: ActionStats(
                    wins=v.get("w", 0),
                    losses=v.get("l", 0),
                    draws=v.get("d", 0),
                    penalty=v.get("p", 0.0),
                    opening_bonus=v.get("ob", 0.0),
                )
                for ak, v in actions.items()
            }
            for sk, actions in raw.items()
        }

    def __len__(self) -> int:
        return len(self._table)
