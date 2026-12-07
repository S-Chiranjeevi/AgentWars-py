"""Trainable 5x5 Fog-of-War Opponent Motion & Trail Predictor for Isolation Arena."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    COLS,
    N_CELLS,
    NEIGHBOR_LISTS,
    NEIGHBOR_MASKS,
    ROWS,
    IsolationObservation,
    chebyshev_dist,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "isolation_predictor.json"

FEATURE_NAMES: tuple[str, ...] = (
    "deg1",
    "dead_end",
    "low_mob",
    "center_dist",
    "bomb_pickup_pull",
    "edge",
    "blast_hazard",
    "approach_me",
    "momentum",
)

# Precompute cell geometry helpers for O(1) lookup
_CELL_RC: tuple[tuple[int, int], ...] = tuple(divmod(i, COLS) for i in range(N_CELLS))
_CELL_CENTER_NORM: tuple[float, ...] = tuple(
    -chebyshev_dist(i, CENTER_CELL) / 4.0 for i in range(N_CELLS)
)
_CELL_IS_EDGE: tuple[float, ...] = tuple(
    1.0 if (r == 0 or r == ROWS - 1 or c == 0 or c == COLS - 1) else 0.0
    for r, c in _CELL_RC
)

# Fallback weights before training file is loaded
_FALLBACK_PROTOTYPES: dict[str, list[float]] = {
    "tactical": [3.5, -5.0, -1.6, 1.4, 2.2, -0.7, -4.5, 0.2, 0.4],
    "aggressive_bomb": [2.2, -4.5, -1.2, 1.8, 5.5, -0.5, -4.0, 0.8, 0.6],
    "mobility": [4.2, -5.0, -1.8, 0.3, 0.5, -0.8, -4.0, 0.0, 0.3],
    "random": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}
_FALLBACK_PRIOR: dict[str, float] = {
    "tactical": 0.45,
    "aggressive_bomb": 0.25,
    "mobility": 0.20,
    "random": 0.10,
}


def extract_move_features(
    u: int,
    v: int,
    passable_no_u: int,
    my_pos: int,
    bomb_pickup_active: bool,
    placed_bomb_cell: int,
    prev_u: Optional[int] = None,
) -> list[float]:
    """Compute the 9-element feature vector for candidate opponent move u -> v."""
    deg1 = (NEIGHBOR_MASKS[v] & passable_no_u).bit_count()
    dead_end = 1.0 if deg1 == 0 else 0.0
    low_mob = 1.0 if deg1 == 1 else 0.0
    center_norm = _CELL_CENTER_NORM[v]
    bomb_pull = center_norm if bomb_pickup_active else 0.0
    edge = _CELL_IS_EDGE[v]
    blast = 1.0 if (placed_bomb_cell >= 0 and (BLAST_MASKS[placed_bomb_cell] & (1 << v))) else 0.0
    approach = -chebyshev_dist(v, my_pos) / 8.0

    momentum = 0.0
    if prev_u is not None and prev_u != u:
        pr, pc = _CELL_RC[prev_u]
        ur, uc = _CELL_RC[u]
        vr, vc = _CELL_RC[v]
        momentum = ((vr - ur) * (ur - pr) + (vc - uc) * (uc - pc)) * 0.5

    return [
        deg1 / 8.0,
        dead_end,
        low_mob,
        center_norm,
        bomb_pull,
        edge,
        blast,
        approach,
        momentum,
    ]


@dataclass
class OpponentMotionModel:
    """Multi-prototype softmax transition model predicting opponent movement under fog of war."""

    prototypes: dict[str, list[float]] = field(
        default_factory=lambda: {k: list(v) for k, v in _FALLBACK_PROTOTYPES.items()}
    )
    prior: dict[str, float] = field(default_factory=lambda: dict(_FALLBACK_PRIOR))
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "OpponentMotionModel":
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        prototypes = {k: [float(x) for x in v] for k, v in data.get("prototypes", {}).items()}
        prior = {k: float(v) for k, v in data.get("prior", {}).items()}
        if not prototypes:
            return cls()
        return cls(
            prototypes=prototypes,
            prior=prior or {k: 1.0 / len(prototypes) for k in prototypes},
            metadata=data.get("metadata", {}),
        )

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "prototypes": self.prototypes,
            "prior": self.prior,
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def blended_weights(self, style_probs: dict[str, float]) -> list[float]:
        """Compute posterior-weighted feature weights across opponent prototypes."""
        n_feat = len(FEATURE_NAMES)
        out = [0.0] * n_feat
        for name, p in style_probs.items():
            w = self.prototypes.get(name)
            if w is None or p <= 0.0:
                continue
            for i in range(n_feat):
                out[i] += p * w[i]
        return out

    def move_distribution(
        self,
        weights: list[float],
        u: int,
        passable: int,
        my_pos: int,
        bomb_pickup_active: bool,
        placed_bomb_cell: int,
        prev_u: Optional[int] = None,
    ) -> list[tuple[int, float]]:
        """Return [(next_cell, probability)] for legal neighbor moves from `u`."""
        passable_no_u = passable & ~(1 << u) & ~(1 << my_pos)
        if placed_bomb_cell >= 0:
            passable_no_u &= ~(1 << placed_bomb_cell)
        cand_mask = NEIGHBOR_MASKS[u] & passable_no_u
        if not cand_mask:
            return []

        cands: list[int] = []
        logits: list[float] = []
        max_l = -1e18
        for v in NEIGHBOR_LISTS[u]:
            if not (cand_mask & (1 << v)):
                continue
            feats = extract_move_features(
                u=u,
                v=v,
                passable_no_u=passable_no_u,
                my_pos=my_pos,
                bomb_pickup_active=bomb_pickup_active,
                placed_bomb_cell=placed_bomb_cell,
                prev_u=prev_u,
            )
            logit = sum(w * f for w, f in zip(weights, feats))
            cands.append(v)
            logits.append(logit)
            if logit > max_l:
                max_l = logit

        exps = [math.exp(max(-30.0, min(30.0, l - max_l))) for l in logits]
        total = sum(exps) or 1.0
        return [(v, e / total) for v, e in zip(cands, exps)]

    def cell_utilities(
        self,
        weights: list[float],
        passable_mask: int,
        my_pos: int,
        bomb_pickup_active: bool,
        placed_bomb_cell: int,
    ) -> list[float]:
        """Precompute O(81) destination log-utilities for fast 81-cell belief propagation."""
        w0, w1, w2, w3, w4, w5, w6, w7 = weights[:8]
        utils = [0.0] * N_CELLS
        bmask = BLAST_MASKS[placed_bomb_cell] if placed_bomb_cell >= 0 else 0
        # Subtract 1 from raw passable neighbor count because source cell `u` becomes a trail
        for v in range(N_CELLS):
            if not (passable_mask & (1 << v)):
                continue
            raw_deg = (NEIGHBOR_MASKS[v] & passable_mask).bit_count()
            deg = max(0, raw_deg - 1)
            dead_end = 1.0 if deg == 0 else 0.0
            low_mob = 1.0 if deg == 1 else 0.0
            cn = _CELL_CENTER_NORM[v]
            bp = cn if bomb_pickup_active else 0.0
            edge = _CELL_IS_EDGE[v]
            blast = 1.0 if (bmask & (1 << v)) else 0.0
            approach = -chebyshev_dist(v, my_pos) / 8.0
            utils[v] = (
                w0 * (deg / 8.0)
                + w1 * dead_end
                + w2 * low_mob
                + w3 * cn
                + w4 * bp
                + w5 * edge
                + w6 * blast
                + w7 * approach
            )
        return utils


_SHARED_MODEL: Optional[OpponentMotionModel] = None


def get_default_motion_model() -> OpponentMotionModel:
    """Lazy-loaded singleton OpponentMotionModel."""
    global _SHARED_MODEL
    if _SHARED_MODEL is None:
        _SHARED_MODEL = OpponentMotionModel.load(DEFAULT_MODEL_PATH)
    return _SHARED_MODEL


def reset_default_motion_model() -> None:
    """Clear cached model (useful after retraining)."""
    global _SHARED_MODEL
    _SHARED_MODEL = None


class BayesianOpponentFilter:
    """Exact 81-cell Bayesian HMM filter for opponent position, style, and unseen trails."""

    def __init__(self, model: Optional[OpponentMotionModel] = None) -> None:
        self.model = model if model is not None else get_default_motion_model()
        self.reset()

    def reset(self) -> None:
        self.turn: int = 0
        self.remembered_trails: int = 0
        self.opp_belief_mask: int = 0
        self.opp_probs: list[float] = [0.0] * N_CELLS
        self.trail_probs: list[float] = [0.0] * N_CELLS
        self.style_probs: dict[str, float] = dict(self.model.prior)
        self.last_seen_opp_pos: Optional[int] = None
        self.prev_seen_opp_pos: Optional[int] = None
        self.last_seen_turn: int = 0
        self.opp_has_bomb: bool = False
        self.last_placed_bomb_cell: Optional[int] = None
        self._prev_obs_snapshot: Optional[tuple[int, int, bool, int, Optional[int]]] = None
        self._unique_prev_opp: Optional[int] = None
        self._prev_pickup_active: bool = False

    def update(self, obs: IsolationObservation) -> tuple[int, int]:
        """Update belief distribution, style posterior, and unseen trail probabilities."""
        # 1. Handle bomb blast clearing trails
        if self.last_placed_bomb_cell is not None and obs.placed_bomb_cell is None:
            blast_mask = BLAST_MASKS[self.last_placed_bomb_cell]
            self.remembered_trails &= ~blast_mask
            m = blast_mask
            while m:
                lsb = m & -m
                self.trail_probs[lsb.bit_length() - 1] = 0.0
                m ^= lsb
            self.last_placed_bomb_cell = None
        if obs.placed_bomb_cell is not None:
            self.last_placed_bomb_cell = obs.placed_bomb_cell

        # 2. Bomb pickup appearing on CENTER_CELL clears any trail on CENTER_CELL
        if obs.bomb_pickup_pos == CENTER_CELL:
            self.remembered_trails &= ~(1 << CENTER_CELL)
            self.trail_probs[CENTER_CELL] = 0.0

        # 3. Check if opponent placed or picked up a bomb on turn - 1
        opp_placed_bomb_last_turn = (
            obs.placed_bomb_cell is not None
            and obs.placed_bomb_placed_turn == obs.turn - 1
            and obs.my_bomb_countdown is None
        )
        opp_picked_bomb_last_turn = (
            self._prev_pickup_active
            and obs.bomb_pickup_pos is None
            and not obs.i_have_bomb
            and not (obs.visible_trails & (1 << CENTER_CELL))
            and obs.placed_bomb_cell is None
        )

        # 4. Track opponent bomb possession
        if obs.bomb_owner == -obs.my_player or opp_picked_bomb_last_turn:
            self.opp_has_bomb = True
        elif obs.bomb_owner == obs.my_player or obs.placed_bomb_cell is not None:
            self.opp_has_bomb = False

        # 5. Vacated-cell trail deduction from previous turn before overwriting opp_probs
        prev_opp_probs = self.opp_probs
        if obs.turn > 1 and not opp_placed_bomb_last_turn:
            if self._unique_prev_opp is not None:
                u = self._unique_prev_opp
                # Opponent uniquely occupied `u` last turn and moved -> `u` is 100% a trail!
                self.remembered_trails |= 1 << u
                self.trail_probs[u] = 1.0
            else:
                for u in range(N_CELLS):
                    p_u = prev_opp_probs[u]
                    if p_u > 1e-4:
                        self.trail_probs[u] = min(1.0, self.trail_probs[u] + p_u)

        # 6. Update exact visible trails inside 5x5 window
        self.remembered_trails = (self.remembered_trails & ~obs.visible_mask) | obs.visible_trails
        vm = obs.visible_mask
        while vm:
            lsb = vm & -vm
            idx = lsb.bit_length() - 1
            self.trail_probs[idx] = 1.0 if (obs.visible_trails & lsb) else 0.0
            vm ^= lsb
        if obs.opp_pos is not None:
            self.trail_probs[obs.opp_pos] = 0.0

        # Promote near-certain unseen trails into remembered_trails? Keep remembered_trails exact
        # for legality safety, while trail_probs stores fractional + certain unseen trails.
        pb_cell = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
        passable = ALL_CELLS_MASK & ~(obs.obstacles | self.remembered_trails | (1 << obs.my_pos))
        if pb_cell >= 0:
            passable &= ~(1 << pb_cell)

        # 7. Online Bayesian opponent style update when an exact move u -> v is observed
        if (
            obs.opp_pos is not None
            and self._unique_prev_opp is not None
            and not opp_placed_bomb_last_turn
            and obs.opp_pos != self._unique_prev_opp
            and self._prev_obs_snapshot is not None
        ):
            u = self._unique_prev_opp
            prev_passable, prev_my, prev_pickup, prev_pb, prev_prev_u = self._prev_obs_snapshot
            if NEIGHBOR_MASKS[u] & (1 << obs.opp_pos):
                updated_styles: dict[str, float] = {}
                total_s = 0.0
                for name, prior_p in self.style_probs.items():
                    w = self.model.prototypes.get(name)
                    if w is None:
                        continue
                    dist = self.model.move_distribution(
                        w,
                        u=u,
                        passable=prev_passable,
                        my_pos=prev_my,
                        bomb_pickup_active=prev_pickup,
                        placed_bomb_cell=prev_pb,
                        prev_u=prev_prev_u,
                    )
                    likelihood = 0.05
                    for cell, prob in dist:
                        if cell == obs.opp_pos:
                            likelihood = max(0.02, prob)
                            break
                    val = max(0.02, prior_p) * likelihood
                    updated_styles[name] = val
                    total_s += val
                if total_s > 0.0:
                    self.style_probs = {k: v / total_s for k, v in updated_styles.items()}

        # 8. Bayesian state propagation for opp_probs
        new_probs = [0.0] * N_CELLS
        if obs.opp_pos is not None:
            new_probs[obs.opp_pos] = 1.0
            if self.last_seen_opp_pos != obs.opp_pos:
                self.prev_seen_opp_pos = self.last_seen_opp_pos
            self.last_seen_opp_pos = obs.opp_pos
            self.last_seen_turn = obs.turn
        elif obs.turn <= 1:
            new_probs[obs.opp_start_pos] = 1.0
            self.last_seen_opp_pos = obs.opp_start_pos
            self.last_seen_turn = 1
        elif opp_placed_bomb_last_turn and obs.placed_bomb_cell is not None:
            new_probs[obs.placed_bomb_cell] = 1.0
            self.prev_seen_opp_pos = self.last_seen_opp_pos
            self.last_seen_opp_pos = obs.placed_bomb_cell
            self.last_seen_turn = obs.turn
        elif opp_picked_bomb_last_turn and not (obs.visible_mask & (1 << CENTER_CELL)):
            new_probs[CENTER_CELL] = 1.0
            self.prev_seen_opp_pos = self.last_seen_opp_pos
            self.last_seen_opp_pos = CENTER_CELL
            self.last_seen_turn = obs.turn
        else:
            blended_w = self.model.blended_weights(self.style_probs)
            hidden_passable = passable & ~obs.visible_mask
            cell_util = self.model.cell_utilities(
                blended_w,
                passable_mask=passable,
                my_pos=obs.my_pos,
                bomb_pickup_active=(obs.bomb_pickup_pos is not None),
                placed_bomb_cell=pb_cell,
            )
            momentum_w = blended_w[8] if len(blended_w) > 8 else 0.0

            for u in range(N_CELLS):
                p_u = prev_opp_probs[u]
                if p_u <= 1e-6:
                    continue
                cand_mask = NEIGHBOR_MASKS[u] & hidden_passable
                if not cand_mask:
                    continue

                # Add slight heading momentum if we saw the opponent's last two steps recently
                use_mom = (
                    momentum_w != 0.0
                    and u == self.last_seen_opp_pos
                    and self.prev_seen_opp_pos is not None
                    and (obs.turn - self.last_seen_turn) <= 2
                )
                if use_mom and self.prev_seen_opp_pos is not None:
                    pr, pc = _CELL_RC[self.prev_seen_opp_pos]
                    ur, uc = _CELL_RC[u]

                cands: list[int] = []
                scores: list[float] = []
                max_s = -1e18
                for v in NEIGHBOR_LISTS[u]:
                    if not (cand_mask & (1 << v)):
                        continue
                    # Self-avoiding walk constraint: strongly suppress stepping back onto likely visited cells
                    empty_prob = max(1e-3, 1.0 - self.trail_probs[v])
                    trail_discount = 1.35 * math.log(empty_prob)
                    s = cell_util[v] + trail_discount
                    if use_mom:
                        vr, vc = _CELL_RC[v]
                        s += momentum_w * ((vr - ur) * (ur - pr) + (vc - uc) * (uc - pc)) * 0.5
                    cands.append(v)
                    scores.append(s)
                    if s > max_s:
                        max_s = s

                if not cands:
                    continue
                exps = [math.exp(max(-20.0, min(20.0, sc - max_s))) for sc in scores]
                denom = sum(exps) or 1.0
                for v, e in zip(cands, exps):
                    new_probs[v] += p_u * (e / denom)

            # Condition on cell survival likelihood: cells almost certainly visited cannot hold opponent
            for i in range(N_CELLS):
                if new_probs[i] > 0.0:
                    empty_p = max(1e-3, 1.0 - self.trail_probs[i])
                    new_probs[i] *= empty_p * empty_p

            total_p = sum(new_probs)
            if total_p <= 1e-12:
                # Fallback to uniform over passable cells outside our 5x5 view
                fallback_mask = hidden_passable
                cnt = fallback_mask.bit_count()
                if cnt > 0:
                    inv = 1.0 / cnt
                    m = fallback_mask
                    while m:
                        lsb = m & -m
                        new_probs[lsb.bit_length() - 1] = inv
                        m ^= lsb
            else:
                inv = 1.0 / total_p
                for i in range(N_CELLS):
                    if new_probs[i] > 0.0:
                        new_probs[i] *= inv

        self.opp_probs = new_probs

        # Rebuild bitmask and record unique cell if collapsed to point mass
        mask = 0
        nonzero_cells = 0
        unique_cell: Optional[int] = None
        for i in range(N_CELLS):
            if new_probs[i] > 1e-6:
                mask |= 1 << i
                nonzero_cells += 1
                unique_cell = i
        if mask == 0:
            mask = passable & ~obs.visible_mask
        self.opp_belief_mask = mask
        self._unique_prev_opp = unique_cell if nonzero_cells == 1 else None
        self._prev_obs_snapshot = (
            passable,
            obs.my_pos,
            obs.bomb_pickup_pos is not None,
            pb_cell,
            self.prev_seen_opp_pos,
        )
        self._prev_pickup_active = obs.bomb_pickup_pos == CENTER_CELL
        self.turn = obs.turn
        return self.opp_belief_mask, self.remembered_trails

    def top_belief_cells(
        self,
        my_pos: int,
        limit: int = 5,
        include_nearest_threat: bool = True,
    ) -> list[tuple[int, float]]:
        """Return top-k `(cell, normalized_prob)` opponent hypotheses."""
        ranked = sorted(
            ((i, p) for i, p in enumerate(self.opp_probs) if p > 1e-5),
            key=lambda item: item[1],
            reverse=True,
        )
        if not ranked:
            return []

        selected = ranked[:limit]
        selected_cells = {c for c, _ in selected}

        # Always keep the highest-probability nearby cell (dist <= 4) so close threats aren't dropped
        if include_nearest_threat:
            near = [
                (i, p)
                for i, p in ranked[limit:]
                if chebyshev_dist(my_pos, i) <= 4 and p >= 0.015
            ]
            if near:
                best_near = max(near, key=lambda item: item[1] / max(1, chebyshev_dist(my_pos, item[0])))
                if best_near[0] not in selected_cells:
                    if len(selected) >= limit:
                        selected[-1] = best_near
                    else:
                        selected.append(best_near)

        total = sum(p for _, p in selected) or 1.0
        return [(c, p / total) for c, p in selected]

    def predicted_opp_centroid(self) -> tuple[float, float]:
        """Expected (row, col) of the hidden opponent."""
        er = 0.0
        ec = 0.0
        for i, p in enumerate(self.opp_probs):
            if p > 1e-6:
                r, c = _CELL_RC[i]
                er += p * r
                ec += p * c
        return er, ec
