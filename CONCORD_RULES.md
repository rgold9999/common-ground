# Concord Rules

Summary of the hackathon presentation deck (`Concord Rules.pptx`) explaining
why CONCORD exists and how it decides.

## Why they disagree

Three cameras watch the same room, each from a different fixed position,
each with a pillar placed to guarantee it a real blind spot. These aren't
illustrative wedges -- they're a direct render of the simulation's own
occlusion math (`perception/geometry.py`), grid-sampled against the actual
line-of-sight check the game runs. Players can occlude each other too, the
same way the pillars do.

So cam1, cam2, and cam3 don't disagree because of a bug or random noise.
They disagree because real obstacles sit between a given camera and part
of the room -- differently for each camera.

## What you just watched

Three independent agents. One certified answer.

Each camera is its own camera -> belief -> LLM stack: it narrates its own
view, which may be wrong, before anything reconciles the cameras against
each other. CONCORD is that reconciliation -- it fuses the three beliefs'
math into one certified answer. What looks like three cameras agreeing by
default, or one shared model answering for all three, is neither: it's
three separate, possibly-conflicting reads resolved by a rule.

## Scenarios differ based on when the music stops

The three playable scenarios (simple passes, a fake pass, an exit/re-entry)
each pause for the "who has the ball?" question at a different point in
their choreography, so the cameras' disagreement at reveal time looks
different scenario to scenario.

## The contract: one certified answer

Each camera narrates its own view; only CONCORD's result is certified.

1. **Confidence = weight** -- a sure camera counts more.
2. **Every guess counts** -- weighted, not just each camera's top pick.
3. **Highest score wins** -- not the most votes.

Math decides. The LLM only narrates.

> Every agent's read is individually valid (partial, not broken);
> reconciliation weighs confidence, never counts votes; the embodied AI
> only narrates what CONCORD already decided.

Across 1,500 tested rounds, CONCORD overruled the naive "most votes /
highest single confidence" rule 2.4% of the time -- not because cameras
disagree constantly, but because CONCORD weighs the *quality* of each
camera's evidence, not just how many cameras happen to lean a direction.

## The math, case 1: corroboration counts

Real round, game scenario 1 (`simple_passes`), seed 9.

| Cam  | Says | Conf |
| ---- | ---- | ---- |
| cam1 | P1   | 92%  |
| cam2 | P3   | 81%  |
| cam3 | P3   | 89%  |

cam2 and cam3 never saw each other's readings, yet independently agreed on
P3. A rule that just picks the single highest-confidence camera gives the
round to cam1's lone 92% on P1. CONCORD sums each camera's full weighted
distribution instead, so two independent, moderately-confident agreements
add up rather than get averaged away -- CONCORD calls it for P3.

**Highest-confidence rule: P1. CONCORD: P3.**

Independent corroboration is itself evidence. A rule that only measures
how sure each witness is -- never how many independently agree -- throws
that away.

## The math, case 2: confusion doesn't dilute

Same scenario, a different reveal moment, seed 46.

| Cam  | Says | Conf |
| ---- | ---- | ---- |
| cam1 | P3   | 89%  |
| cam2 | P3   | 32%  |
| cam3 | P2   | 85%  |

cam2's reading is barely better than a coin flip. A naive average-by-pick
rule drags P3's group score down to 60% (89% and 32% averaged), below
P2's clean 85%, and flips the answer to P2. CONCORD doesn't let a weak
reading dilute a strong one the same way an average does -- it still
lands on P3.

**Average-by-pick rule: P2. CONCORD: P3.**

Same underlying rule as case 1, a different failure mode: there it was
missing corroboration; here it's letting confusion dilute confidence.
Both are fixed by the same math, not two different patches.

---

*This file summarizes `Concord Rules.pptx`, the deck presented at the
hackathon. The build log for the underlying game is in `STATUS.md`.*
