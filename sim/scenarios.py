"""Deterministic scenario definitions.

A scenario is pure data: a scripted path per player and a timeline of ball
events (passes, fake passes). Given a scenario and a time t, the world state
is a pure function of t, so replays are exactly reproducible from the seed
and no physics simulation or random walk is involved.
"""

from __future__ import annotations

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
class Scenario:
    key: str
    name: str
    seed: int
    duration_s: float
    initial_holder: str
    player_paths: dict[str, PlayerPath]
    pass_events: list[PassEvent] = field(default_factory=list)
    fake_pass_events: list[FakePassEvent] = field(default_factory=list)

    def player_pos(self, player_id: str, t: float) -> tuple[float, float]:
        return _pos_at(self.player_paths[player_id], t)

    def _holder_at(self, t: float) -> str:
        holder = self.initial_holder
        for pe in self.pass_events:
            if t >= pe.t_end:
                holder = pe.to_id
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


def scenario_simple_passes() -> Scenario:
    # Kept clear of the pillar's x-range (630-710) entirely, so the camera's
    # sightline to any point here can never cross it.
    p1 = [(0.0, (150.0, 200.0))]
    p2 = [(0.0, (480.0, 150.0))]
    p3 = [(0.0, (280.0, 580.0))]
    return Scenario(
        key="1",
        name="simple_passes",
        seed=1,
        duration_s=24.0,
        initial_holder="P1",
        player_paths={"P1": p1, "P2": p2, "P3": p3},
        pass_events=[
            PassEvent(3.0, 3.5, "P1", "P2"),
            PassEvent(7.0, 7.5, "P2", "P3"),
            PassEvent(11.0, 11.5, "P3", "P1"),
            PassEvent(15.0, 15.5, "P1", "P2"),
            PassEvent(19.0, 19.5, "P2", "P3"),
        ],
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
    return Scenario(
        key="2",
        name="walk_behind",
        seed=2,
        duration_s=20.0,
        initial_holder="P1",
        player_paths={"P1": p1, "P2": p2, "P3": p3},
    )


def scenario_fake_pass() -> Scenario:
    p1 = [(0.0, (300.0, 350.0))]
    p2 = [(0.0, (780.0, 350.0))]
    p3 = [(0.0, (500.0, 600.0))]
    return Scenario(
        key="3",
        name="fake_pass",
        seed=3,
        duration_s=20.0,
        initial_holder="P1",
        player_paths={"P1": p1, "P2": p2, "P3": p3},
        fake_pass_events=[FakePassEvent(5.0, 5.8, "P1", "P2")],
    )


SCENARIOS: dict[str, Scenario] = {}


def _register() -> None:
    for builder in (scenario_simple_passes, scenario_walk_behind, scenario_fake_pass):
        s = builder()
        SCENARIOS[s.key] = s


_register()


def get_scenario(key: str) -> Scenario:
    return SCENARIOS[key]
