"""Turn recent detection events into short, human-readable facts.

Pure code, no LLM. This is the only place "what happened" content is
derived from evidence; the LLM/template layer only phrases these facts,
it never adds new ones.
"""

from __future__ import annotations


def summarize_evidence(evidence: list[dict]) -> list[str]:
    facts: list[str] = []
    for e in evidence:
        t = e["t"]
        etype = e["type"]
        if etype == "ball_seen":
            if e.get("holder"):
                conf = e.get("conf")
                conf_str = f", detector confidence {conf:.2f}" if conf is not None else ""
                facts.append(f"t={t:.1f}s: ball seen held by {e['holder']}{conf_str}")
            else:
                pos = e.get("pos", (None, None))
                facts.append(f"t={t:.1f}s: ball seen in flight near ({pos[0]:.0f}, {pos[1]:.0f})")
        elif etype == "ball_lost":
            last_holder = e.get("last_holder")
            tail = f" (last with {last_holder})" if last_holder else ""
            facts.append(f"t={t:.1f}s: ball lost from view{tail}")
        elif etype == "person_pos":
            facts.append(f"t={t:.1f}s: {e['id']} seen in frame")
        elif etype == "person_left_view":
            facts.append(f"t={t:.1f}s: {e['id']} left the camera's view")
    return facts
