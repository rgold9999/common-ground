# Hackathon summary: Common Ground — camera agents and Concord

*As submitted to the December 2026 Embodied AI hackathon.*

**Team:** Rich Gold (inspired by GSM's Cisco Live scenarios and Meraki
LLM-enabled cameras)

**Concept:** A three-cup shell game for cameras: three players move a ball,
three pillars create blind spots, three camera agents each narrate what
they saw. CONCORD weights each camera's confidence and picks one certified
answer ("math decides; the LLM only narrates"). The audience guessed live
(ground truth: player 1; the embodied-AI aggregate said P1 at 83%
confidence). Over 1,500 simulated rounds the cameras agreed 97.6% of the
time; CONCORD overruled in the other 2.4%, which is where it matters (e.g.
tracking a person across many cameras in a station or airport).

## Mid-round: three cameras, three blind spots

Each camera has its own real blind spot (pillar, pillar_2, pillar_3) and
its own read on who has the ball, logged in a running chain of custody
before CONCORD ever sees it.

![Gameplay: who has the ball?](assets/hackathon/screenshot_035_gameplay.jpg)

## Reveal: CONCORD reconciles three partial reads

cam1, cam2, and cam3 each lean a different way at middling confidence
(0.59, 0.60, 0.53); CONCORD reconciles them into one answer at 33%
confidence, still correctly P1 -- not by vote, but by weighing each
camera's evidence.

![Round over: CONCORD's reconciled answer](assets/hackathon/screenshot_038_round_over.jpg)

## The contract

![The contract: one certified answer](assets/hackathon/screenshot_039_contract.jpg)

---

*See `CONCORD_RULES.md` for the full presentation-deck summary, and
`STATUS.md` for the build log behind it.*
