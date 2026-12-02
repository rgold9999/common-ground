"""Non-interactive demo: run the demo robot scenario, print each robot's
agree/disagree tally against the ceiling camera, and show a few flagged
disagreements with their reason.

Usage: python -m robots.demo
"""

from __future__ import annotations

import sys

from robots.robot_scenario import build_demo_robot_scenario
from robots.stream import generate_robot_claims, summarize_claims


def main() -> int:
    rscenario = build_demo_robot_scenario()
    records = generate_robot_claims(rscenario)
    summary = summarize_claims(records)

    print(f"scenario: {rscenario.base.name}  robots: {list(rscenario.robot_paths.keys())}")
    print()
    for rid, row in summary.items():
        pct = row["agree"] / row["total"] if row["total"] else 0.0
        print(f"{rid}: {row['agree']}/{row['total']} agree with the ceiling camera ({pct:.0%})")

    disagreements = [r for r in records if not r["agrees"]]
    print(f"\n{len(disagreements)} disagreements flagged; showing up to 5:")
    for r in disagreements[:5]:
        print(
            f"  t={r['t']:5.1f}  {r['robot_id']}  reason={r['disagreement_reason']}  "
            f"robot_claims_holder={r['claimed_holder']}  ceiling_holder={r['ceiling_holder']}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
