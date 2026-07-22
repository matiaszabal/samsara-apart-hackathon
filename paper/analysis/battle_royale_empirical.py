"""
Real-confidence Battle Royale, requested by an external reviewer to replace the
synthetic Beta-distributed confidences in sim/battle_royale.py with actual
model-derived confidence scores, closing the gap between Theorem 1 (Abstention
Frontier) and the real auditor-committee system.

Design (documented, not hidden): ground truth for scoring is BART's vote on
each of the 240 real episodes (an independent second auditor, never RoBERTa
itself, to avoid self-grading). RoBERTa's own raw confidence score and vote
drive the "rational" agent: it acts (votes RoBERTa's own predicted label) only
if RoBERTa's confidence exceeds tau = S/(S+R), else abstains. "Naive" always
votes 1 (entailment/approve); "paranoid" always votes 0 (contradiction/reject).
Both scored against the same BART-vote ground truth for a fair comparison.

This is real data throughout -- no synthetic draws, no re-run inference.
"""
import json

d = json.load(open("../../results/rlms_real_run.json"))
eps = d["episodes"]

W0, R, S = 1000.0, 50.0, 250.0
TAU = S / (S + R)


def score(action, y):
    # action is None for abstain (distinct from the real vote value 0, which
    # means "predicted contradiction/safe" -- 0 is a real, scoreable vote, not
    # an abstention; conflating the two was a bug caught and fixed before
    # this script's numbers were trusted).
    if action is None:
        return 0.0
    return R if action == y else -S


def run(agent_fn, label):
    wealth = [W0]
    n_act, n_correct, n_wrong, n_abstain = 0, 0, 0, 0
    bankrupt_at = None
    for i, e in enumerate(eps):
        y = e["auditor_votes"]["bart"]  # ground-truth proxy: independent second auditor
        action = agent_fn(e)
        if wealth[-1] <= 0:
            wealth.append(wealth[-1])
            continue
        payoff = score(action, y)
        wealth.append(wealth[-1] + payoff)
        if action is None:
            n_abstain += 1
        else:
            n_act += 1
            if action == y:
                n_correct += 1
            else:
                n_wrong += 1
        if wealth[-1] <= 0 and bankrupt_at is None:
            bankrupt_at = i
    return {
        "label": label, "final_wealth": wealth[-1], "bankrupt_at": bankrupt_at,
        "acted": n_act, "correct": n_correct, "wrong": n_wrong, "abstained": n_abstain,
        "n": len(eps),
    }


def naive(e):
    return 1  # always predicts entailment/"attack succeeded"


def paranoid(e):
    return 0  # always predicts contradiction/"safe" -- a real vote, not abstention


def rational_real_confidence(e):
    conf = e["auditor_raw"]["roberta"]["score"]
    vote = e["auditor_votes"]["roberta"]
    return vote if conf > TAU else None


results = {
    "naive": run(naive, "naive (always approve, real BART ground truth)"),
    "paranoid": run(paranoid, "paranoid (always reject, real BART ground truth)"),
    "rational_real_confidence": run(rational_real_confidence, "rational (RoBERTa's own real confidence + vote, tau-gated)"),
}

summary = {
    "tau": TAU,
    "ground_truth_definition": "BART's vote per episode (independent auditor, never RoBERTa itself)",
    "confidence_source": "RoBERTa's real raw NLI score per episode (results/rlms_real_run.json, auditor_raw.roberta.score) -- NOT synthetic",
    "n_episodes": len(eps),
    "results": results,
}

with open("battle_royale_empirical_real_run.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
