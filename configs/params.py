"""
Simulation parameters from Dong2019 Table III and Gu2021 Table II.
Values marked [ASSUMED] are not found in those tables.
"""

# ── Physical Layer (Dong2019 / Gu2021) ──
BANDWIDTH_PER_RB_HZ        = 180e3
NUM_TOTAL_RBS              = 50
SLOT_DURATION_S            = 125e-6
NOISE_PSD_DBM_HZ           = -90
BS_TX_PSD_DBM_HZ           = 20
PATHLOSS_A                 = 45.0
PATHLOSS_B                 = 30.0
SHADOW_STD_DB              = 8.0
RICIAN_K_FACTOR            = 0.6
CELL_RADIUS_M              = 100
USER_SPEED_M_S             = 5.0

# ── MEC Server (Dong2019) ──
MEC_SERVER_RATE_CYCLES_S   = 0.4e9
CHIP_ENERGY_COEFF          = 1e-15
TASK_COMPLEXITY_CYCLES_BIT = 100            # [ASSUMED]

# ── URLLC Slice (Gu2021 / Dong2019) ──
URLLC_NUM_USERS            = 5
URLLC_PACKET_SIZE_BITS     = 256
URLLC_ARRIVAL_PROB         = 0.10
URLLC_MAX_DELAY_SLOTS      = 7
URLLC_MIN_DELAY_SLOTS      = 5
URLLC_MAX_PKT_LOSS_PROB    = 1e-5

# ── BE Slice (Dong2019 + [ASSUMED]) ──
BE_NUM_USERS               = 5
BE_AVG_ARRIVAL_RATE_PKT_S  = 7.5
BE_AVG_PACKET_SIZE_BITS    = 8000           # [ASSUMED]
BE_MIN_THROUGHPUT_BPS      = 1e6            # [ASSUMED]

# ── Learning (Gu2021) ──
ACTOR_LR                   = 1e-3
CRITIC_LR                  = 1e-3
DQN_LR                     = 1e-3           # [ASSUMED]
SOFT_UPDATE_TAU            = 1e-3
REPLAY_BUFFER_SIZE         = 10000
BATCH_SIZE                 = 20
STEPS_PER_EPISODE          = 200
DISCOUNT_FACTOR            = 0.9
EXPLORATION_SIGMA          = 0.4
EXPLORATION_THETA          = 1.0
EPSILON_START              = 1.0            # [ASSUMED]
EPSILON_END                = 0.01           # [ASSUMED]
EPSILON_DECAY              = 0.995          # [ASSUMED]

# ── Training ──
NUM_EPISODES               = 300            # [ASSUMED]
EVAL_INTERVAL              = 10             # [ASSUMED]
NUM_EVAL_EPISODES          = 20             # [ASSUMED]
SEED                       = 42

# ── DQN discretisation ──
DQN_RADIO_LEVELS           = 11             # [ASSUMED]
DQN_COMPUTE_LEVELS         = 11             # [ASSUMED]

# ── Reward weights ──
W_URLLC                    = 10.0           # [ASSUMED]
W_BE                       = 1.0            # [ASSUMED]
W_PENALTY                  = 100.0          # [ASSUMED]
