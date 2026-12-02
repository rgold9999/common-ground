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

## Decisions made without asking (per working rules)

- Python 3.12 used for the venv (3.11 not available on this machine; 3.12 has wheels for all required packages).
- M1 renders the camera FOV cone and occluder for visual context only; actual visibility/occlusion math (line-of-sight checks) is deferred to M2 (perception), per the milestone split in the brief.
- Scenario `t` is a pure function of scenario + time (no physics stepping), which makes determinism and restarts trivial and is why `seed` is currently just metadata; it will matter once M2 adds noisy/dropped detections.
