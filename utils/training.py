"""Generic training loop for any agent on the SlicingEnv."""

import numpy as np
from digital_twin.environment import SlicingEnv
from configs.params import NUM_EPISODES, STEPS_PER_EPISODE, EVAL_INTERVAL, NUM_EVAL_EPISODES


def train(agent, env: SlicingEnv, tag: str = "agent"):
    """
    Returns
    -------
    history : dict with lists of per-episode metrics.
    """
    history = {"episode": [], "reward": [], "urllc_pkt_loss": [],
               "be_throughput": [], "urllc_ok_rate": []}

    for ep in range(1, NUM_EPISODES + 1):
        state = env.reset()
        agent.reset_noise()
        ep_reward = 0.0

        for _ in range(STEPS_PER_EPISODE):
            action = agent.select_action(state, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.store(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            ep_reward += reward
            if done:
                break

        # epsilon decay for DQN
        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()

        # ── periodic evaluation ──
        if ep % EVAL_INTERVAL == 0:
            metrics = evaluate(agent, env)
            history["episode"].append(ep)
            history["reward"].append(metrics["reward"])
            history["urllc_pkt_loss"].append(metrics["urllc_pkt_loss"])
            history["be_throughput"].append(metrics["be_throughput"])
            history["urllc_ok_rate"].append(metrics["urllc_ok_rate"])
            print(f"[{tag}] ep {ep:4d} | R {metrics['reward']:8.2f} | "
                  f"loss {metrics['urllc_pkt_loss']:.2e} | "
                  f"tput {metrics['be_throughput']:.2e} | "
                  f"ok {metrics['urllc_ok_rate']:.2%}")

    return history


def evaluate(agent, env: SlicingEnv):
    rewards, losses, tputs, oks = [], [], [], []
    for _ in range(NUM_EVAL_EPISODES):
        state = env.reset()
        ep_r = 0.0
        ep_loss, ep_tput, ep_ok, steps = 0, 0, 0, 0
        for _ in range(STEPS_PER_EPISODE):
            action = agent.select_action(state, explore=False)
            next_state, reward, done, info = env.step(action)
            ep_r += reward
            ep_loss += info["urllc_pkt_loss"]
            ep_tput += info["be_throughput"]
            ep_ok += info["urllc_ok"]
            steps += 1
            state = next_state
            if done:
                break
        rewards.append(ep_r)
        losses.append(ep_loss / steps)
        tputs.append(ep_tput / steps)
        oks.append(ep_ok / steps)
    return {
        "reward": float(np.mean(rewards)),
        "urllc_pkt_loss": float(np.mean(losses)),
        "be_throughput": float(np.mean(tputs)),
        "urllc_ok_rate": float(np.mean(oks)),
    }
