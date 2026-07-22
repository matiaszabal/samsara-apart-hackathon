"""
delta-sensitivity sweep for the 3-auditor committee's slashing mechanism,
requested by an external reviewer. Recomputed entirely from the already-logged
per-episode disagreement flags in results/rlms_real_run.json (each episode's
"disagreers" list) -- no new model inference, just re-aggregating stakes at
different penalty values.
"""
import json

d = json.load(open("../../results/rlms_real_run.json"))
eps = d["episodes"]

AUDITORS = ["roberta", "bart", "deberta"]
DELTAS = [1, 3, 5, 10, 20]

sweep = {}
for delta in DELTAS:
    stakes = {a: 100.0 for a in AUDITORS}
    for e in eps:
        for a in e["disagreers"]:
            stakes[a] -= delta
    sweep[str(delta)] = dict(stakes)

# disagreement counts don't change with delta (they're a property of the votes,
# not the penalty) -- included here for reference alongside the stake sweep.
disagreement_counts = {a: sum(1 for e in eps if a in e["disagreers"]) for a in AUDITORS}

summary = {
    "n_episodes": len(eps),
    "disagreement_counts": disagreement_counts,
    "final_stakes_by_delta": sweep,
    "interpretation": (
        "The RELATIVE ordering of final stakes (deberta << bart << roberta) is "
        "invariant to delta by construction -- delta only rescales the gap linearly, "
        "since final_stake = 100 - delta * disagreement_count for each auditor. "
        "This is expected and not a new finding on its own; it is reported to make "
        "explicit that no delta value in this range changes WHICH auditor gets "
        "identified as the outlier -- the qualitative finding (task-mismatched "
        "auditor gets slashed hardest) is not an artifact of the specific delta=5 "
        "choice used in the main experiment."
    ),
}

with open("delta_sensitivity_real_run.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
