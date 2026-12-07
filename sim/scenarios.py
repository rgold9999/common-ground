"""Deterministic scenario definitions.

A scenario is pure data: a scripted path per player and a timeline of ball
events (passes, fake passes). Given a scenario and a time t, the world state
is a pure function of t, so replays are exactly reproducible from the seed
and no physics simulation or random walk is involved.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from sim.entities import BallSnapshot, BallState, PlayerSnapshot, WorldSnapshot

Keyframe = tuple[float, tuple[float, float]]  # (t, (x, y))
PlayerPath = list[Keyframe]


def _lerp(a: tuple[float, float], b: tuple[float, float], frac: float) -> tuple[float, float]:
    frac = max(0.0, min(1.0, frac))
    return (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)


def _pos_at(path: PlayerPath, t: float) -> tuple[float, float]:
    if t <= path[0][0]:
        return path[0][1]
    if t >= path[-1][0]:
        return path[-1][1]
    for (t0, p0), (t1, p1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            frac = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return _lerp(p0, p1, frac)
    return path[-1][1]


def _apply_swaps(
    paths: dict[str, PlayerPath],
    swap_times: list[float],
    swap_duration: float,
    rng: random.Random,
    candidates: list[str] | None = None,
    offset: float = 70.0,
) -> None:
    """Mutates paths in place: at each time in swap_times (must be sorted
    ascending), two players physically exchange whatever position they are
    each currently at, over swap_duration seconds. The player *labels*
    (P1/P2/P3) never move with them -- that's what makes it confusing to
    track "the player in the corner" rather than "player P1" once swaps
    start happening. `candidates` restricts which players can be chosen
    (e.g. bystanders only, leaving a scenario's main actor alone)."""
    player_ids = candidates if candidates is not None else list(paths.keys())
    for st in swap_times:
        a, b = rng.sample(player_ids, 2)
        pos_a = paths[a][-1][1]
        pos_b = paths[b][-1][1]

        # Walking the same straight line in opposite directions would put
        # both players exactly on top of each other at the midpoint (and
        # have one occlude the other en route). Instead each bows out to
        # a different side of the direct line, like two people stepping
        # around each other -- still crosses, never collides.
        dx, dy = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
        length = math.hypot(dx, dy)
        mid = ((pos_a[0] + pos_b[0]) / 2.0, (pos_a[1] + pos_b[1]) / 2.0)
        if length > 0:
            perp = (-dy / length, dx / length)
        else:
            perp = (1.0, 0.0)
        mid_a = (mid[0] + perp[0] * offset, mid[1] + perp[1] * offset)
        mid_b = (mid[0] - perp[0] * offset, mid[1] - perp[1] * offset)

        t_mid = st + swap_duration / 2.0
        t_end = st + swap_duration
        paths[a].append((st, pos_a))
        paths[a].append((t_mid, mid_a))
        paths[a].append((t_end, pos_b))
        paths[b].append((st, pos_b))
        paths[b].append((t_mid, mid_b))
        paths[b].append((t_end, pos_a))


@dataclass(frozen=True)
class PassEvent:
    t_start: float
    t_end: float
    from_id: str
    to_id: str


@dataclass(frozen=True)
class FakePassEvent:
    t_start: float
    t_end: float
    by_id: str
    toward_id: str


@dataclass(frozen=True)
class ConcealEvent:
    """The holder puts the ball behind their back: it stays with them, but
    perception can never see it (see perception/camera.py), regardless of
    whether the holder themself is visible."""

    t_start: float
    t_end: float
    holder_id: str


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    seed: int
    duration_s: float
    initial_holder: str
    player_paths: dict[str, PlayerPath]
    pass_events: list[PassEvent] = field(default_factory=list)
    fake_pass_events: list[FakePassEvent] = field(default_factory=list)
    conceal_events: list[ConcealEvent] = field(default_factory=list)
    # Opt-in only: draws the pillar's blind spot overlay (sim/renderer.py's
    # draw_camera_shadow). False for every existing scenario -- only
    # camera_blind_spot (key "7", illustrative, not in the playable
    # rotation) sets this, so nothing about the other six changes.
    show_camera_shadow: bool = False

    def player_pos(self, player_id: str, t: float) -> tuple[float, float]:
        return _pos_at(self.player_paths[player_id], t)

    def _holder_changes(self) -> list[tuple[float, str]]:
        changes = [(pe.t_end, pe.to_id) for pe in self.pass_events]
        changes.sort(key=lambda item: item[0])
        return changes

    def _holder_at(self, t: float) -> str:
        holder = self.initial_holder
        for t_end, new_holder in self._holder_changes():
            if t >= t_end:
                holder = new_holder
        return holder

    def _active_pass(self, t: float) -> PassEvent | None:
        # Half-open [t_start, t_end): at t_end the pass has completed and
        # _holder_at already reflects the new holder, so there is no instant
        # at which both would disagree about who has the ball.
        for pe in self.pass_events:
            if pe.t_start <= t < pe.t_end:
                return pe
        return None

    def _active_fake_pass(self, t: float) -> FakePassEvent | None:
        for fe in self.fake_pass_events:
            if fe.t_start <= t <= fe.t_end:
                return fe
        return None

    def _active_conceal(self, t: float) -> ConcealEvent | None:
        for ce in self.conceal_events:
            if ce.t_start <= t < ce.t_end:
                return ce
        return None

    def ball_at(self, t: float) -> BallSnapshot:
        active = self._active_pass(t)
        if active is not None:
            frac = 0.0 if active.t_end == active.t_start else (t - active.t_start) / (
                active.t_end - active.t_start
            )
            from_pos = self.player_pos(active.from_id, active.t_start)
            to_pos = self.player_pos(active.to_id, active.t_end)
            pos = _lerp(from_pos, to_pos, frac)
            return BallSnapshot(
                pos=pos,
                state=BallState.IN_FLIGHT,
                holder=None,
                in_flight_pair=(active.from_id, active.to_id),
            )

        holder = self._holder_at(t)
        holder_pos = self.player_pos(holder, t)

        conceal = self._active_conceal(t)
        if conceal is not None and conceal.holder_id == holder:
            return BallSnapshot(pos=holder_pos, state=BallState.HELD_CONCEALED, holder=holder)

        fake = self._active_fake_pass(t)
        if fake is not None and fake.by_id == holder:
            # Cosmetic nudge toward the (fake) receiver and back; the ball
            # never actually leaves the holder's hand.
            toward_pos = self.player_pos(fake.toward_id, t)
            span = fake.t_end - fake.t_start
            frac = 0.0 if span == 0 else (t - fake.t_start) / span
            bump = 1.0 - abs(2 * frac - 1.0)  # 0 -> 1 -> 0 triangle wave
            nudge_frac = 0.35 * max(0.0, min(1.0, bump))
            pos = _lerp(holder_pos, toward_pos, nudge_frac)
            return BallSnapshot(pos=pos, state=BallState.HELD_VISIBLE, holder=holder)

        return BallSnapshot(pos=holder_pos, state=BallState.HELD_VISIBLE, holder=holder)

    def snapshot_at(self, t: float) -> WorldSnapshot:
        players = {
            pid: PlayerSnapshot(id=pid, pos=self.player_pos(pid, t))
            for pid in self.player_paths
        }
        return WorldSnapshot(t=t, players=players, ball=self.ball_at(t))


def scenario_simple_passes(n_passes: int = 30, n_swaps: int = 8, seed: int = 1) -> Scenario:
    """Players start static while the ball circulates P1 -> P2 -> P3 ->
    P1 ... (n_passes total, minimum a dozen, up to 100); partway through,
    players start swapping places with each other while the ball keeps
    moving, so tracking "who has it" by position alone stops working and
    you have to actually track identity. n_swaps (2-10) controls how often.

    The three stations below are kept clear of the pillar's x-range
    (630-710) entirely, so the camera's sightline to any point here, or
    any straight path between two of them (what a swap walks along), can
    never cross it -- swaps only ever move a player between these three
    pre-verified-safe points, never to an arbitrary new spot.
    """
    stations = {"P1": (150.0, 200.0), "P2": (480.0, 150.0), "P3": (280.0, 580.0)}
    paths: dict[str, PlayerPath] = {pid: [(0.0, pos)] for pid, pos in stations.items()}

    order = ["P1", "P2", "P3"]
    interval_s = 3.0
    pass_events: list[PassEvent] = []
    holder_idx = 0
    for i in range(n_passes):
        frm = order[holder_idx % 3]
        holder_idx += 1
        to = order[holder_idx % 3]
        t_start = interval_s * (i + 1)
        pass_events.append(PassEvent(t_start, t_start + 0.5, frm, to))
    duration_s = interval_s * (len(pass_events) + 1)

    # Players stay put for the first ~20% of the round (per the opening
    # "static while the ball moves" phase), then swaps start, timed to
    # begin just before a pass so each swap is still mid-motion when the
    # ball is released -- maximally confusing.
    rng = random.Random(seed)
    first_swap_pass = max(1, int(n_passes * 0.2))
    candidate_passes = list(range(first_swap_pass, n_passes))
    swap_duration = 2.5
    chosen = sorted(rng.sample(candidate_passes, min(n_swaps, len(candidate_passes))))
    swap_times = [max(0.0, pass_events[i].t_start - 1.0) for i in chosen]
    _apply_swaps(paths, swap_times, swap_duration, rng)

    return Scenario(
        key="1",
        name="simple_passes",
        seed=seed,
        duration_s=duration_s,
        initial_holder="P1",
        player_paths=paths,
        pass_events=pass_events,
    )


def scenario_walk_behind() -> Scenario:
    # P1 carries the ball across the room, passing behind the pillar
    # (sim/config.OCCLUDERS "pillar", x in [460, 520]) as seen from the
    # camera near the top wall.
    p1 = [
        (0.0, (150.0, 350.0)),
        (5.0, (420.0, 350.0)),
        (8.0, (560.0, 350.0)),
        (12.0, (750.0, 350.0)),
        (20.0, (750.0, 350.0)),
    ]
    p2 = [(0.0, (850.0, 550.0))]
    p3 = [(0.0, (150.0, 550.0))]
    paths = {"P1": p1, "P2": p2, "P3": p3}
    # a couple of bystander swaps (P1 is busy with the walk-behind itself,
    # so left alone) for some background confusion alongside the main trick
    _apply_swaps(paths, [4.0, 14.0], 2.0, random.Random(2), candidates=["P2", "P3"])
    return Scenario(
        key="2",
        name="walk_behind",
        seed=2,
        duration_s=20.0,
        initial_holder="P1",
        player_paths=paths,
    )


def scenario_fake_pass(n_laps: int = 6, seed: int = 3) -> Scenario:
    # Real passes circulate the ball P1 -> P2 -> P3 -> P1 -> P2 (like
    # simple_passes), with two fake-out nudges sprinkled in between real
    # passes -- a single isolated fake with no other ball movement read as
    # "nothing is happening" for most of the round.
    #
    # Reuses simple_passes' exact triangle (not fake_pass's old, unrelated
    # one): every pairwise edge between these three points is already
    # verified clear of the pillar, which matters now that real passes
    # (not just a static nudge) fly directly between them.
    #
    # n_laps=6 (up from 3): game/round.py's pick_target_pause_t never
    # auto-pauses before min_pass_events_before_pause (12) completed
    # passes. With only 9 passes (3 laps) that 12th-pass floor collapsed
    # onto the scenario's own last pass, which is also >= pause_max_frac
    # of the (then-shorter) duration -- so lo==hi exactly and every seed
    # auto-paused at the identical instant (confirmed empirically: 1500
    # seeds, 1 distinct pause time). 6 laps gives a real ~12s pause window
    # (36.5-48.4s) after the 12th pass, the same mechanism scenario 1 has.
    p1 = [(0.0, (150.0, 200.0))]
    p2 = [(0.0, (480.0, 150.0))]
    p3 = [(0.0, (280.0, 580.0))]
    paths = {"P1": p1, "P2": p2, "P3": p3}

    cycle = [("P1", "P2"), ("P2", "P3"), ("P3", "P1")]
    interval_s = 3.0
    pass_events = [
        PassEvent(interval_s * (i + 1), interval_s * (i + 1) + 0.5, frm, to)
        for i, (frm, to) in enumerate(cycle * n_laps)
    ]
    duration_s = interval_s * (len(pass_events) + 1)

    # three fake-outs, each in a "holding" window between two real passes,
    # by whoever actually holds the ball then (P3, in this schedule)
    fake_pass_events = [
        FakePassEvent(7.0, 7.8, "P3", "P1"),
        FakePassEvent(16.0, 16.8, "P3", "P1"),
        FakePassEvent(25.0, 25.8, "P3", "P2"),
    ]

    # Same swap mechanic as simple_passes (any two of the three players
    # physically swap places). Six swaps packed every 3s through the pause
    # window (36.5-48.4s) -- not just one -- because the thing that
    # actually lets CONCORD overrule the naive rule isn't occlusion by
    # itself, it's a camera's rare (1%/tick, perception/config.py
    # id_swap_rate) detector mislabel landing *fresh* (within about a
    # tick of the reveal instant) instead of decaying away first; these
    # times were picked by directly scanning the detection stream (see
    # scratchpad/tune_s3.py in STATUS.md's dated notes) for ones that
    # actually produce a strong (>85%), confidently-WRONG camera reading
    # inside the window, not just more occlusion.
    rng = random.Random(seed)
    swap_times = [33.0, 36.0, 39.0, 42.0, 45.0, 48.0]
    _apply_swaps(paths, swap_times, 2.5, rng)

    return Scenario(
        key="3",
        name="fake_pass",
        seed=seed,
        duration_s=duration_s,
        initial_holder="P1",
        player_paths=paths,
        pass_events=pass_events,
        fake_pass_events=fake_pass_events,
    )


def scenario_concealed_ball() -> Scenario:
    # Same clear-of-the-pillar triangle as fake_pass; the only thing
    # happening is P1 concealing the ball behind their back and later
    # revealing it again, holder unchanged throughout.
    p1 = [(0.0, (300.0, 350.0))]
    p2 = [(0.0, (780.0, 350.0))]
    p3 = [(0.0, (500.0, 600.0))]
    paths = {"P1": p1, "P2": p2, "P3": p3}
    # bystander swaps (P1 is concealing, left alone) for background confusion
    _apply_swaps(paths, [3.0, 18.0], 2.0, random.Random(4), candidates=["P2", "P3"])
    return Scenario(
        key="4",
        name="concealed_ball",
        seed=4,
        duration_s=26.0,
        initial_holder="P1",
        player_paths=paths,
        # two conceal/reveal cycles, so the belief recovery pattern is
        # visibly a repeatable behavior, not a one-off
        conceal_events=[ConcealEvent(5.0, 11.0, "P1"), ConcealEvent(15.0, 21.0, "P1")],
    )


def scenario_exit_reenter() -> Scenario:
    # P1 carries the ball out past the camera's range (bottom-left corner
    # is >760px from the camera at (500, 10), see sim/config.py), then
    # walks back into view.
    # three exit/re-enter cycles, so the belief recovery pattern repeats
    # rather than happening only once.
    #
    # A third cycle (46-56) and a 3-pass shuffle per home window (instead
    # of 2) were added for the same reason as fake_pass' extra laps:
    # pick_target_pause_t's 12-completed-passes floor used to collapse
    # onto this scenario's own last scripted pass (only 7 total), which
    # also sat right at pause_max_frac of the old, shorter duration --
    # lo==hi exactly, so every seed auto-paused at the identical instant
    # (confirmed empirically: 1500 seeds, 1 distinct pause time, and at
    # it every camera already had a clear line of sight). 13 passes plus
    # a longer tail opens a real ~12s window (59.9-72.2s) after the 12th.
    #
    # That wider window alone wasn't enough, though (confirmed: still 0
    # overrules in 3000 simulated rounds with just one bystander swap in
    # it): occlusion makes a camera uncertain, it doesn't make it
    # confidently WRONG, and only the latter can actually beat the naive
    # rule. Confidently-wrong needs a camera's rare (1%/tick,
    # perception/config.py id_swap_rate) detector mislabel to land fresh
    # (within about a tick of the reveal), which also has to survive the
    # live game's own perception-tick accumulator (it doesn't fire on a
    # clean 0.2s grid -- see game/run_game.py's _perception_acc). The 8
    # swap times below were picked by directly scanning the detection
    # stream with that same accumulator (scratchpad/scan_realistic.py in
    # STATUS.md's dated notes) for ones that actually produce a strong
    # (>85%), confidently-wrong camera reading inside the window.
    p1 = [
        (0.0, (300.0, 350.0)),
        (6.0, (40.0, 680.0)),
        (10.0, (40.0, 680.0)),
        (16.0, (300.0, 350.0)),
        (20.0, (300.0, 350.0)),
        (26.0, (40.0, 680.0)),
        (30.0, (40.0, 680.0)),
        (36.0, (300.0, 350.0)),
        (40.0, (300.0, 350.0)),
        (46.0, (40.0, 680.0)),
        (50.0, (40.0, 680.0)),
        (56.0, (300.0, 350.0)),
        (62.0, (300.0, 350.0)),
    ]
    p2 = [(0.0, (780.0, 350.0))]
    p3 = [(0.0, (600.0, 600.0))]  # not directly behind P2 on the same camera ray
    paths = {"P1": p1, "P2": p2, "P3": p3}
    # bystander swaps (P1 is busy exiting/re-entering, left alone); the
    # first three (4.0, 24.0, 44.0) are just background confusion, as
    # before -- the five packed into 51.0-70.5 are the ones tuned (see
    # above) to land a fresh, confidently-wrong camera reading inside
    # the pause window.
    _apply_swaps(
        paths,
        [4.0, 24.0, 44.0, 51.0, 61.5, 64.5, 67.5, 70.5],
        2.0,
        random.Random(6),
        candidates=["P2", "P3"],
    )
    return Scenario(
        key="6",
        name="exit_reenter",
        seed=6,
        pass_events=[
            # a quick real lap before P1 departs at t=6, so the ball
            # visibly moves between all three players first instead of
            # sitting with P1 for the whole scenario
            PassEvent(1.0, 1.5, "P1", "P2"),
            PassEvent(2.0, 2.5, "P2", "P3"),
            PassEvent(3.0, 3.5, "P3", "P1"),
            # a quick triangle shuffle during each "back home" window
            # (16-20, 36-40, 56-62) between P1's exit trips, so the ball
            # keeps changing hands throughout instead of just sitting
            # with P1 the rest of the round -- it only ever leaves with
            # P1 on departure because P1 is the one who walks out of
            # frame each time.
            PassEvent(17.0, 17.5, "P1", "P2"),
            PassEvent(18.2, 18.7, "P2", "P3"),
            PassEvent(19.4, 19.9, "P3", "P1"),
            PassEvent(37.0, 37.5, "P1", "P2"),
            PassEvent(38.2, 38.7, "P2", "P3"),
            PassEvent(39.4, 39.9, "P3", "P1"),
            PassEvent(57.0, 57.5, "P1", "P2"),
            PassEvent(58.2, 58.7, "P2", "P3"),
            PassEvent(59.4, 59.9, "P3", "P1"),
            PassEvent(60.6, 61.1, "P1", "P2"),
        ],
        duration_s=92.0,
        initial_holder="P1",
        player_paths=paths,
    )


def scenario_camera_blind_spot() -> Scenario:
    """Illustrative only -- not in game/round.py's PLAYABLE_SCENARIO_KEYS,
    so the live audience game is completely untouched by this. P1 carries
    the ball in a straight line through the pillar's permanent blind spot
    from the camera's one fixed position, and pauses there for several
    seconds (long enough to read clearly, not just flash past), so the
    dev viewer (sim/run_scenario.py) can show concretely where the camera
    is and what it structurally cannot see from there.

    (700.0, 460.0) is the pause point: confirmed, not eyeballed, by
    grid-sampling perception.geometry.line_of_sight_clear against the
    real camera/pillar in sim.config -- it sits well inside the blocked
    region with margin on every side, not right at its edge.
    """
    p1 = [
        (0.0, (300.0, 460.0)),
        (5.0, (700.0, 460.0)),
        (11.0, (700.0, 460.0)),
        (16.0, (300.0, 460.0)),
        (20.0, (300.0, 460.0)),
    ]
    p2 = [(0.0, (150.0, 150.0))]
    p3 = [(0.0, (850.0, 150.0))]
    return Scenario(
        key="7",
        name="camera_blind_spot",
        seed=7,
        duration_s=20.0,
        initial_holder="P1",
        player_paths={"P1": p1, "P2": p2, "P3": p3},
        show_camera_shadow=True,
    )


SCENARIOS: dict[str, Scenario] = {}


def _register() -> None:
    for builder in (
        scenario_simple_passes,
        scenario_walk_behind,
        scenario_fake_pass,
        scenario_concealed_ball,
        scenario_exit_reenter,
        scenario_camera_blind_spot,
    ):
        s = builder()
        SCENARIOS[s.key] = s


_register()


def get_scenario(key: str) -> Scenario:
    return SCENARIOS[key]
