"""Plotting utilities: comparison curves for DQN vs DDPG."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_comparison(ddpg_hist: dict, dqn_hist: dict, out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)

    metrics = [
        ("reward",         "Average Reward",              "Reward"),
        ("urllc_pkt_loss", "URLLC Avg Packet Loss Prob",  "Packet Loss Probability"),
        ("be_throughput",  "BE Average Throughput (bps)",  "Throughput (bps)"),
        ("urllc_ok_rate",  "URLLC QoS Satisfaction Rate",  "Satisfaction Rate"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (key, title, ylabel) in zip(axes, metrics):
        ax.plot(ddpg_hist["episode"], ddpg_hist[key],
                "b-o", markersize=3, label="DDPG")
        ax.plot(dqn_hist["episode"], dqn_hist[key],
                "r-s", markersize=3, label="DQN")
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        if key == "urllc_pkt_loss":
            ax.set_yscale("log")

    plt.tight_layout()
    path = os.path.join(out_dir, "dqn_vs_ddpg_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved comparison plot → {path}")
    return path
