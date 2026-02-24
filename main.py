#!/usr/bin/env python3
"""
main.py — Train DDPG and DQN on the same Digital Twin environment
            and compare their slicing performance.

Digital Twin design follows Dong et al. (2019) & Gu et al. (2021).
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from configs.params import SEED
from digital_twin.environment import SlicingEnv
from agents.ddpg_agent import DDPGAgent
from agents.dqn_agent import DQNAgent
from utils.training import train
from utils.plotting import plot_comparison


def main():
    print("=" * 60)
    print("  DQN vs DDPG for Radio + Compute Slicing")
    print("  Digital Twin with URLLC + BE slices")
    print("=" * 60)

    # ── environments (same seed → same scenarios) ──
    env_ddpg = SlicingEnv(seed=SEED)
    env_dqn  = SlicingEnv(seed=SEED)

    state_dim = env_ddpg.state_dim
    action_dim = env_ddpg.action_dim

    # ── agents ──
    ddpg = DDPGAgent(state_dim, action_dim, seed=SEED)
    dqn  = DQNAgent(state_dim, seed=SEED)

    # ── train DDPG ──
    print("\n>>> Training DDPG …")
    ddpg_hist = train(ddpg, env_ddpg, tag="DDPG")

    # ── train DQN ──
    print("\n>>> Training DQN …")
    dqn_hist = train(dqn, env_dqn, tag="DQN")

    # ── plot comparison ──
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    fig_path = plot_comparison(ddpg_hist, dqn_hist, out_dir=out_dir)

    # ── summary table ──
    print("\n" + "=" * 60)
    print("  FINAL PERFORMANCE (last evaluation window)")
    print("=" * 60)
    fmt = "{:<22s} {:>14s} {:>14s}"
    print(fmt.format("Metric", "DDPG", "DQN"))
    print("-" * 52)
    for key, label in [("reward", "Avg Reward"),
                       ("urllc_pkt_loss", "URLLC Pkt Loss"),
                       ("be_throughput", "BE Throughput"),
                       ("urllc_ok_rate", "URLLC QoS OK %")]:
        d_val = ddpg_hist[key][-1] if ddpg_hist[key] else float("nan")
        q_val = dqn_hist[key][-1] if dqn_hist[key] else float("nan")
        if key == "urllc_pkt_loss":
            print(fmt.format(label, f"{d_val:.2e}", f"{q_val:.2e}"))
        elif key == "urllc_ok_rate":
            print(fmt.format(label, f"{d_val:.2%}", f"{q_val:.2%}"))
        else:
            print(fmt.format(label, f"{d_val:.2f}", f"{q_val:.2f}"))
    print("=" * 60)


if __name__ == "__main__":
    main()
