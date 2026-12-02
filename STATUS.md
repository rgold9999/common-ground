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

## Decisions made without asking (per working rules)

- Python 3.12 used for the venv (3.11 not available on this machine; 3.12 has wheels for all required packages).
