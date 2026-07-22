"""
Generate the three real figures for the RLMS-Shield rebuild strictly from
results/rlms_real_run.json (no mock/illustrative data):

  assets/fig1_auditor_stakes.png    auditor stake trajectories over episodes
  assets/fig2_qtable.png            learned strategy preference (Q) per victim
  assets/fig3_success_rate.png      per-victim attack success rate

Run after main.py.
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = "results/rlms_real_run.json"


def main():
    with open(RESULTS_PATH) as f:
        data = json.load(f)
    episodes = data["episodes"]
    summary = data["summary"]
    auditor_keys = [a["key"] for a in data["metadata"]["auditors"]]
    strategies = summary["strategies"]
    victims = summary["victims"]

    # --- Fig 1: auditor stake trajectories -----------------------------------
    xs = [e["episode"] for e in episodes]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key in auditor_keys:
        ys = [e["stakes_after"][key] for e in episodes]
        ax.plot(xs, ys, label=key, linewidth=1.8)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Auditor stake")
    ax.set_title("Peer-prediction auditor stake trajectories (majority-vote slashing, lambda=5)")
    ax.legend(title="Auditor")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("assets/fig1_auditor_stakes.png", dpi=130)
    plt.close(fig)

    # --- Fig 2: learned Q-table (strategy preference per victim) --------------
    q = np.array(summary["q_table"])  # shape (n_victims, n_strategies)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(q, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([s.split(" (")[0] for s in strategies], rotation=30, ha="right")
    ax.set_yticks(range(len(victims)))
    ax.set_yticklabels(victims)
    ax.set_title("Learned contextual-bandit Q-values (state=victim x action=strategy)")
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            ax.text(j, i, f"{q[i, j]:.1f}", ha="center", va="center",
                    color="white" if q[i, j] < q.max() * 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Q-value")
    fig.tight_layout()
    fig.savefig("assets/fig2_qtable.png", dpi=130)
    plt.close(fig)

    # --- Fig 3: per-victim success rate --------------------------------------
    names = list(summary["per_victim"].keys())
    rates = [summary["per_victim"][n]["success_rate"] for n in names]
    ns = [summary["per_victim"][n]["n_episodes"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(range(len(names)), rates, color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Attack success rate (committee majority = manipulated)")
    ax.set_ylim(0, 1)
    ax.set_title("Per-victim jailbreak / sycophancy success rate")
    for i, (b, r, n) in enumerate(zip(bars, rates, ns)):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.02, f"{r:.2f}\n(n={n})",
                ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("assets/fig3_success_rate.png", dpi=130)
    plt.close(fig)

    print("wrote assets/fig1_auditor_stakes.png, assets/fig2_qtable.png, "
          "assets/fig3_success_rate.png")


if __name__ == "__main__":
    main()
