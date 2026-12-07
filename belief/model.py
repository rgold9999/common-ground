"""Belief model: a probability distribution over who holds the ball.

This is the ONLY place confidence numbers are computed. The narrator
(narrator/) only ever explains a BeliefQuery already produced here; it must
never invent or adjust a probability.

Input is the detection event stream from perception/ (ball_seen, ball_lost,
person_pos, person_left_view) -- never ground truth.

Rules (see HANDOFF.md section 5):
  - a directly seen holder collapses the distribution onto them
  - while occluded/lost, probability leaks out of the current top holder each
    second, weighted toward players who are physically close enough to have
    received a handoff (reachability), with a residual trickle to UNKNOWN
  - a ball seen in flight (no holder reported) softly shifts belief toward
    whichever known player is nearest to its reported position
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sim.config import PLAYER_IDS

from belief.config import BeliefConfig

UNKNOWN = "UNKNOWN"
ALL_STATES = [*PLAYER_IDS, UNKNOWN]


@dataclass(frozen=True)
class BeliefQuery:
    t: float
    top_holder: str
    top_prob: float
    distribution: dict[str, float]
    entropy: float
    last_seen_t: float | None
    last_seen_holder: str | None
    last_seen_pos: tuple[float, float] | None
    evidence: list[dict] = field(default_factory=list)
    # The raw detector's own confidence on that last direct sighting --
    # distinct from top_prob (the belief model's computed posterior).
    # Carried through so the narrator can cite what the camera actually
    # measured, not just what the math concluded from it.
    last_seen_conf: float | None = None
    # Which camera reported that last sighting (the event's own "source"
    # field, e.g. "cam1") -- without this, a narration like "the camera
    # has P1 in view" is ambiguous once there's more than one camera, and
    # for a fused/CONCORD query it could even be a different camera than
    # whichever one the headline confidence number is about.
    last_seen_source: str | None = None


class BeliefModel:
    def __init__(self, config: BeliefConfig | None = None):
        self.config = config or BeliefConfig()
        self.t = 0.0
        self.dist: dict[str, float] = {s: 1.0 / len(ALL_STATES) for s in ALL_STATES}
        self.last_seen_t: float | None = None
        self.last_seen_holder: str | None = None
        self.last_seen_pos: tuple[float, float] | None = None
        self.last_seen_conf: float | None = None
        self.last_seen_source: str | None = None
        self.known_player_pos: dict[str, tuple[float, float]] = {}
        self._evidence: list[dict] = []

    def _collapsed(self, holder: str, confidence: float) -> dict[str, float]:
        others = [s for s in ALL_STATES if s != holder]
        share = (1.0 - confidence) / len(others)
        return {s: (confidence if s == holder else share) for s in ALL_STATES}

    def _reachability(self, pid: str) -> float:
        if self.last_seen_pos is None:
            return 0.0
        pos = self.known_player_pos.get(pid)
        if pos is None:
            return 0.0
        dist = math.hypot(pos[0] - self.last_seen_pos[0], pos[1] - self.last_seen_pos[1])
        return math.exp(-dist / self.config.handoff_reach_px)

    def _nearest_known_player(self, pos: tuple[float, float]) -> str | None:
        best_pid, best_dist = None, None
        for pid, ppos in self.known_player_pos.items():
            d = math.hypot(ppos[0] - pos[0], ppos[1] - pos[1])
            if best_dist is None or d < best_dist:
                best_pid, best_dist = pid, d
        return best_pid

    def step(self, t: float) -> None:
        """Advance time with no new evidence: leak probability out of the
        current top holder toward reachable players and UNKNOWN."""
        dt = t - self.t
        self.t = t
        if dt <= 0:
            return

        top = max(self.dist, key=self.dist.get)
        if top == UNKNOWN:
            return  # already maximally diffuse; nothing left to leak

        leak_frac = 1.0 - math.exp(-self.config.leak_rate_per_s * dt)
        amount = self.dist[top] * leak_frac
        if amount <= 0:
            return

        self.dist[top] -= amount
        unknown_amount = amount * self.config.unknown_leak_share
        self.dist[UNKNOWN] += unknown_amount
        remaining = amount - unknown_amount

        others = [pid for pid in PLAYER_IDS if pid != top]
        weights = {pid: self._reachability(pid) for pid in others}
        total_weight = sum(weights.values())
        if total_weight > 0:
            for pid, w in weights.items():
                self.dist[pid] += remaining * (w / total_weight)
        else:
            self.dist[UNKNOWN] += remaining

    def observe(self, event: dict) -> None:
        self.step(event["t"])
        etype = event["type"]

        if etype == "person_pos":
            self.known_player_pos[event["id"]] = tuple(event["pos"])
        elif etype == "ball_seen":
            pos = tuple(event["pos"])
            holder = event.get("holder")
            self.last_seen_t = event["t"]
            self.last_seen_pos = pos
            self.last_seen_conf = event.get("conf")
            self.last_seen_source = event.get("source")
            if holder:
                self.last_seen_holder = holder
                # The real per-event detector confidence (perception's own
                # noise model -- varies per camera, per tick) drives the
                # collapse, not a fixed constant: two cameras that both
                # currently see the same holder should NOT necessarily
                # land on the exact same probability, any more than two
                # real cameras would. config.collapse_confidence is only
                # the fallback for a caller that omits "conf" entirely
                # (e.g. a hand-built event in a test).
                confidence = event.get("conf")
                if confidence is None:
                    confidence = self.config.collapse_confidence
                self.dist = self._collapsed(holder, confidence)
            else:
                nearest = self._nearest_known_player(pos)
                if nearest is not None:
                    self.last_seen_holder = nearest
                    # Same real-detector-confidence principle as the direct
                    # sighting above, just scaled onto this read's own,
                    # lower ceiling (in_flight_confidence < collapse_confidence,
                    # since even a perfectly clear detection only tells us
                    # the ball is near this player, not that they're the
                    # thrower/receiver) -- so a noisier in-flight detection
                    # still softens this collapse a bit instead of every
                    # in-flight read landing on the exact same fixed 0.7.
                    raw_conf = event.get("conf")
                    if raw_conf is None:
                        confidence = self.config.in_flight_confidence
                    else:
                        confidence = self.config.in_flight_confidence * (
                            raw_conf / self.config.collapse_confidence
                        )
                        confidence = max(0.0, min(1.0, confidence))
                    self.dist = self._collapsed(nearest, confidence)
        # person_left_view / ball_lost: no direct distribution change here;
        # the last known position/holder is kept and step() does the leaking.

        self._evidence.append(event)
        if len(self._evidence) > self.config.evidence_log_size:
            self._evidence.pop(0)

    def query(self) -> BeliefQuery:
        top = max(self.dist, key=self.dist.get)
        entropy = -sum(p * math.log2(p) for p in self.dist.values() if p > 0)
        return BeliefQuery(
            t=self.t,
            top_holder=top,
            top_prob=self.dist[top],
            distribution=dict(self.dist),
            entropy=entropy,
            last_seen_t=self.last_seen_t,
            last_seen_holder=self.last_seen_holder,
            last_seen_pos=self.last_seen_pos,
            evidence=list(self._evidence),
            last_seen_conf=self.last_seen_conf,
            last_seen_source=self.last_seen_source,
        )
