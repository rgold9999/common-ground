# Common Ground

Three independent camera agents watch the same room. Each has its own real,
geometrically-verified blind spot, its own Bayesian belief about who holds
the ball, and its own LLM narrator describing what *it* thinks happened.
When the audience asks "who has the ball?", the three cameras don't just
vote -- their beliefs are reconciled by CONCORD, a confidence-weighted
fusion rule, into one certified answer.

Built for the Outshift by Cisco Embodied AI hackathon.

## What's here

- `sim/` -- the room, the players, the ball, and the scripted scenarios
  (passes, fakes, exits/re-entries, blind spots) each camera watches.
- `perception/` -- each camera's geometry (line-of-sight, occlusion by
  pillars and other players) and its detection noise (drops, jitter,
  id-swaps).
- `belief/` -- the per-camera Bayesian belief model, and `concord.py`,
  the confidence-weighted fusion rule that reconciles all three into one
  answer.
- `narrator/` -- turns a camera's belief into language: an LLM backend
  (Anthropic) when `ANTHROPIC_API_KEY` is set, an offline template
  narrator otherwise.
- `game/` -- the playable pygame app: play a scenario, pause for a
  question, compare the audience's guess, a single video-analytics
  camera, and the CONCORD-fused answer against ground truth, and keep
  score.
- `robots/` -- an independent layer of scripted robot observers riding
  along on top of a scenario, compared against a ceiling camera.
- `adapters/` -- optional real-webcam + real-ball-tracking adapters, for
  running the same pipeline against a live camera instead of the
  simulation.
- `tests/` -- the test suite (pytest).

## Setup

Requires Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`anthropic` is only needed if you want the LLM-backed narrator; without
`ANTHROPIC_API_KEY` set, everything falls back to the offline template
narrator automatically.

## Running it

Play the game:

```bash
python -m game.run_game
```

Controls: space=pause, return=ask "who has the ball?" right now, 1-3=jump
to a scenario, f=cycle playback speed, esc=quit; at the question
screen 1/2/3=guess that player, u=guess unknown.

Other entry points:

```bash
python -m sim.run_scenario   # sim + perception only, no belief/narration
python -m narrator.demo      # non-interactive: belief -> narrator, no pygame window
python -m robots.demo        # non-interactive: scripted robots vs. a ceiling camera
python smoke_test.py         # minimal pygame smoke test
```

`adapters/run_webcam.py` wires a real webcam + ball color tracker into the
same pipeline instead of the simulation; see its module docstring before
running it (it opens your camera).

## Tests

```bash
pytest
```

See `HACKATHON_SUMMARY.md` for the as-submitted hackathon writeup (with
screenshots), `CONCORD_RULES.md` for a summary of the presentation deck
(why CONCORD exists and how it decides), and `STATUS.md` for the running
build log: what was built in what order, and why.
