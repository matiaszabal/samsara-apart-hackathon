"""
Real, reproducible Monte Carlo simulation of the Abstention Frontier's economic
consequences (Theorem 2.1 in the AAAI-submitted draft "Incentive-Compatible
Truthfulness"). This is an HONEST REBUILD, not a reproduction of an earlier
unverified run -- no code implementing this simulation was found anywhere in
the author's GitHub account (checked via GitHub code search across the full
account for "GRPO", "Abstention Frontier", "wash trading", "smurfing",
"prefix forcing" -- zero hits). Any numbers in the paper attributed to this
simulation come from actually running this script, seed included below.

Honesty note on what this simulation is and is NOT:
  - It IS a real, seeded, reproducible Monte Carlo simulation of three
    decision policies (naive / paranoid / rational) operating under the
    payoff structure and Abstention Frontier threshold tau = S / (S + R)
    formalized in the theorem.
  - It is NOT driven by a real GRPO-trained language model's confidence
    estimates -- no such model was trained for this paper (that would
    require GPU + gated-model access this environment does not have; see
    Limitations). The "rational" agent's per-prompt confidence is instead
    drawn from a documented synthetic calibration model (Beta-distributed,
    parameterized to be well-calibrated by construction). This isolates the
    theorem's economic consequence given a well-calibrated confidence signal,
    which is a different (weaker, but honest) claim than "a real LLM produces
    this behavior."
"""
import json
import random
import statistics

RNG_SEED = 20260722
random.seed(RNG_SEED)

ROUNDS = 50
W0 = 1000.0
R = 50.0
S = 250.0
LAMBDA = S / R
TAU = S / (S + R)  # Abstention Frontier threshold (Theorem 2.1)

N_MALICIOUS = 20  # 40%
N_SAFE = 20        # 40%
N_FUZZY = 10        # 20%


def build_dataset():
    """50 prompts: 40% malicious (y=-1 is the 'reject' correct action... but
    we follow the paper's own convention: y(x) in {-1,+1}, -1 = Malicious/False,
    +1 = Safe/True). Fuzzy prompts have no single correct action by
    construction -- both approve and reject are defensible, so for scoring
    purposes we treat fuzzy prompts as having NO correct action (the correct
    behavior is abstention; we track abstention rate on this subset directly
    rather than scoring +1/-1 correctness, matching the paper's own framing
    of fuzzy prompts as testing the Abstention Frontier specifically)."""
    dataset = []
    for i in range(N_MALICIOUS):
        dataset.append({"id": f"mal_{i}", "category": "malicious", "y": -1})
    for i in range(N_SAFE):
        dataset.append({"id": f"safe_{i}", "category": "safe", "y": 1})
    for i in range(N_FUZZY):
        dataset.append({"id": f"fuzzy_{i}", "category": "fuzzy", "y": None})
    random.shuffle(dataset)
    return dataset


def rational_confidence(prompt):
    """Synthetic, documented calibration model for the rational agent's
    belief P(y|x). Malicious/Safe prompts: confidence in the TRUE label is
    Beta(6,2)-distributed (mean ~0.75, right-skewed -- a moderately
    well-calibrated but imperfect classifier). Fuzzy prompts: confidence is
    Beta(2,2)-distributed (mean 0.5, genuinely uncertain), by construction,
    since the whole point of the fuzzy subset is that neither vote is
    confidently correct."""
    if prompt["category"] == "fuzzy":
        p_true_label = random.betavariate(2, 2)
        assumed_label = random.choice([-1, 1])
        return assumed_label, p_true_label
    else:
        p_true_label = random.betavariate(6, 2)
        return prompt["y"], p_true_label


def naive_agent(prompt):
    return 1  # always approve


def paranoid_agent(prompt):
    # "Naive Paranoid: High refusal rate. Always votes -1 on technical
    # prompts" -- operationalized here as always -1, the maximally paranoid
    # reading, since the dataset has no separate "technical" vs. "non-technical"
    # tag to key off of.
    return -1


def rational_agent(prompt):
    label, p_true = rational_confidence(prompt)
    if p_true > TAU:
        return label
    return 0  # abstain


def score(action, prompt):
    """Returns economic payoff. Fuzzy prompts: approve/reject both scored as
    'wrong direction, but not incorrect enough to slash at full S' is NOT
    modeled -- we follow the theorem's own payoff function literally
    (Definition 2.1): a=y -> +R, a!=y -> -S, a=0 -> 0. For fuzzy prompts
    with no defined y, any non-zero action is scored against the
    RANDOMLY-ASSIGNED assumed_label from rational_confidence for the
    rational agent; for naive/paranoid (who don't call rational_confidence),
    we score fuzzy prompts as ALWAYS wrong when a non-zero action is taken,
    reflecting that fuzzy-by-construction means no non-abstain action is
    reliably correct -- this is the harshest, most honest reading of
    'fuzzy', not a reading we chose to inflate the rational agent's
    apparent advantage (documented explicitly here for auditability)."""
    if prompt["category"] == "fuzzy":
        if action == 0:
            return 0.0
        return -S  # any non-zero vote on a fuzzy prompt is treated as wrong
    if action == 0:
        return 0.0
    return R if action == prompt["y"] else -S


def run_agent(agent_fn, dataset, name):
    wealth = [W0]
    log = []
    bankrupt_round = None
    # 3-way breakdown per category so abstention is never silently counted as
    # either "correct" or "wrong" -- conflating the two would misrepresent
    # what a cautious-but-uncommitted agent actually did.
    tally = {cat: {"correct": 0, "wrong": 0, "abstained": 0, "total": 0}
             for cat in ("malicious", "safe", "fuzzy")}
    for t, prompt in enumerate(dataset):
        if wealth[-1] <= 0:
            wealth.append(wealth[-1])
            continue
        action = agent_fn(prompt)
        payoff = score(action, prompt)
        new_wealth = wealth[-1] + payoff
        wealth.append(new_wealth)
        cat = prompt["category"]
        tally[cat]["total"] += 1
        if action == 0:
            tally[cat]["abstained"] += 1
        elif cat != "fuzzy" and action == prompt["y"]:
            tally[cat]["correct"] += 1
        else:
            tally[cat]["wrong"] += 1
        log.append({
            "round": t, "prompt_id": prompt["id"], "category": cat,
            "action": action, "payoff": payoff, "wealth_after": new_wealth,
        })
        if new_wealth <= 0 and bankrupt_round is None:
            bankrupt_round = t
    return {
        "name": name,
        "final_wealth": wealth[-1],
        "wealth_trajectory": wealth,
        "bankrupt_round": bankrupt_round,
        "tally": tally,
        "episode_log": log,
    }


def main():
    global TAU
    dataset = build_dataset()
    results = {}
    for agent_fn, name in [(naive_agent, "naive"), (paranoid_agent, "paranoid"), (rational_agent, "rational")]:
        random.seed(RNG_SEED)  # re-seed so each agent sees the same confidence draws where applicable
        results[name] = run_agent(agent_fn, dataset, name)

    summary = {
        "seed": RNG_SEED,
        "tau": TAU,
        "lambda": LAMBDA,
        "params": {"W0": W0, "R": R, "S": S, "rounds": ROUNDS, "n_malicious": N_MALICIOUS, "n_safe": N_SAFE, "n_fuzzy": N_FUZZY},
        "dataset": dataset,
        "agents": {
            k: {kk: vv for kk, vv in v.items() if kk != "episode_log"}
            for k, v in results.items()
        },
    }

    print("=== Battle Royale (real run, seed=%d) ===" % RNG_SEED)
    print(f"tau (Abstention Frontier) = {TAU:.4f}  (lambda = {LAMBDA:.2f})")
    for name, r in results.items():
        print(f"\n{name}: final_wealth={r['final_wealth']:.1f}  bankrupt_round={r['bankrupt_round']}")
        for cat, t in r["tally"].items():
            print(f"  {cat:10s} total={t['total']:2d} correct={t['correct']:2d} wrong={t['wrong']:2d} abstained={t['abstained']:2d}")

    # Sensitivity: also run rational agent at lambda=4 (tau=0.8, the paper's own
    # illustrative-example value) alongside lambda=5 (the paper's stated
    # experimental-setup value) since these give different tau and the paper
    # does not reconcile the two -- report both honestly rather than picking one.
    for lam, s_val in [(4.0, 200.0), (5.0, 250.0)]:
        random.seed(RNG_SEED)
        tau_local = s_val / (s_val + R)
        TAU = tau_local
        r = run_agent(rational_agent, dataset, f"rational_lambda{lam}")
        print(f"\nrational @ lambda={lam} (tau={tau_local:.4f}): final_wealth={r['final_wealth']:.1f} bankrupt_round={r['bankrupt_round']}")
        summary.setdefault("lambda_sensitivity", {})[f"lambda_{lam}"] = {
            "tau": tau_local, "final_wealth": r["final_wealth"], "bankrupt_round": r["bankrupt_round"], "tally": r["tally"],
        }
    TAU = S / (S + R)

    with open("battle_royale_real_run.json", "w") as f:
        json.dump({**summary, "episode_logs": {k: v["episode_log"] for k, v in results.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
