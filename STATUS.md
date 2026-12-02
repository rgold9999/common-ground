# STATUS

Honesty labels for each capability: **Built**, **Simulated**, or **Mocked**.

| Capability | Label | Notes |
|---|---|---|
| Room, players, ball (world model) | Simulated | 2D Pygame simulation, not a real room |
| Camera / perception | Simulated | Virtual camera with FOV cone, occlusion, noise; not a real camera feed |
| Belief model (confidence numbers) | Built | Pure code, probability math, unit tested |
| Narrator (LLM explanation) | Built / Mocked | Built when `ANTHROPIC_API_KEY` is set; falls back to a template narrator (Mocked) otherwise. Never invents or adjusts probabilities. |
| Robot claims | Not started | Stretch milestone M7, simulated agents only |
| Webcam adapter | Not started | Stretch milestone M8 |
| Meraki adapter | Not started | Bonus milestone M9, only if a camera becomes available |

## Milestone log

- M0 (Setup): done — venv (Python 3.12), deps installed, package layout scaffolded, Pygame smoke test passes, pytest passes
- M1 (Sim and ground truth): done — scenarios 1-3 (simple passes, walk-behind, fake pass) are pure deterministic functions of time; `sim/run_scenario.py` plays them interactively (space/r/1-3/g controls) and logs ground truth to `data/runs/*.jsonl`; 8 unit tests cover determinism, pass/holder transitions, fake-pass non-transfer, and replay file structure
- M2 (Virtual perception): done — `perception/` implements FOV + line-of-sight occlusion (by the pillar or by another player's body), configurable detection noise (drop_rate, positional jitter, rare id swap), and emits the brief's exact event schema (`ball_seen`/`ball_lost`/`person_pos`/`person_left_view`) to a separate `*_detections_*.jsonl` file from ground truth. The live viewer draws a green/red ring per player/ball showing current detection status. 16 new unit tests (24 total) cover geometry, per-scenario visibility, and stream determinism/schema/edge-event correctness. Building this exposed and fixed real room-layout issues in M1 (see decisions below)

## Decisions made without asking (per working rules)

- Python 3.12 used for the venv (3.11 not available on this machine; 3.12 has wheels for all required packages).
- M1 renders the camera FOV cone and occluder for visual context only; actual visibility/occlusion math (line-of-sight checks) is deferred to M2 (perception), per the milestone split in the brief.
- Scenario `t` is a pure function of scenario + time (no physics stepping), which makes determinism and restarts trivial and is why `seed` is currently just metadata; it will matter once M2 adds noisy/dropped detections.
- Widened the camera FOV from 110 to 150 degrees and moved the pillar from near the camera to the walk-behind path's own depth: a pillar near the camera casts a long perspective shadow across most of the far room, which both broke scenario 1's "all visible" and made walk-behind's occlusion window much longer than intended. A pillar at the crossing depth casts a short, localized shadow instead.
- A flying ball is exempted from being occluded by its own thrower/receiver's bodies (`BallSnapshot.in_flight_pair`), since right after release the ball sits close enough to the passer that, depending on camera angle, their own body could otherwise "block" the view of their own throw. A third, uninvolved player can still occlude it (that is how walk-behind's occlusion works).
- Detection noise model: continuous updates (`person_pos`/`ball_seen`) are each independently subject to `drop_rate`; the edge events (`person_left_view`/`ball_lost`) are driven by the true visibility signal and always fire, so they model a detector that eventually notices an exit even if it misses individual frames.
