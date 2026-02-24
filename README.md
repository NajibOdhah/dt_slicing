# Digital Twin for DQN vs DDPG Network Slicing Comparison

## Overview
This repository implements a **digital twin** environment for offline training and comparison of **DDPG** (continuous actions) and **DQN** (discrete actions) agents performing joint **radio and compute resource slicing** across two network slices:
- **URLLC slice**: Ultra-Reliable Low-Latency Communications
- **BE slice**: Best Effort

## Architecture
```
dt_slicing/
├── configs/
│   └── params.py              # All simulation parameters (Dong2019 Table III, Gu2021 Table II)
├── digital_twin/
│   ├── channel_model.py       # 3GPP channel: path loss, shadowing, Rician fading
│   ├── traffic_generator.py   # Bernoulli (URLLC) + Poisson (BE) traffic
│   ├── qos_engine.py          # Analytical QoS: finite blocklength, queueing, MEC delay
│   └── environment.py         # Gym-like SlicingEnv orchestrating all DT modules
├── agents/
│   ├── ddpg_agent.py          # Actor-Critic with OU noise (continuous actions)
│   └── dqn_agent.py           # Q-Network with ε-greedy (discrete action grid)
├── utils/
│   ├── replay_buffer.py       # Shared experience replay
│   ├── training.py            # Generic train/evaluate loop
│   └── plotting.py            # Comparison figures
├── results/                   # Output plots
└── main.py                    # Entry point: trains both agents, plots comparison
```

## Parameters
- **Network/Physical layer**: Dong et al. (2019), Table III
- **Learning setup**: Gu et al. (2021), Table II
- **Assumed values**: Clearly marked `[ASSUMED]` in `configs/params.py`

## Usage
```bash
pip install torch numpy scipy matplotlib
cd dt_slicing
python main.py
```

## References
- Dong et al., "Deep Learning for Hybrid 5G Services in MEC Systems: Learn from a Digital Twin," IEEE TWC, 2019.
- Gu et al., "Knowledge-Assisted Deep Reinforcement Learning in 5G Scheduler Design," IEEE JSAC, 2021.
