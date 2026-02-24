"""
Digital Twin environment for joint radio + compute slicing.
Gym-like interface: reset() → state, step(action) → (state, reward, done, info).
"""

import numpy as np
from configs.params import (
    NUM_TOTAL_RBS, MEC_SERVER_RATE_CYCLES_S,
    URLLC_NUM_USERS, BE_NUM_USERS,
    URLLC_PACKET_SIZE_BITS, URLLC_ARRIVAL_PROB,
    URLLC_MAX_PKT_LOSS_PROB, URLLC_MAX_DELAY_SLOTS,
    BE_AVG_ARRIVAL_RATE_PKT_S, BE_AVG_PACKET_SIZE_BITS,
    TASK_COMPLEXITY_CYCLES_BIT, SLOT_DURATION_S,
    STEPS_PER_EPISODE, W_URLLC, W_BE, W_PENALTY, BE_MIN_THROUGHPUT_BPS,
)
from digital_twin.channel_model import ChannelModel
from digital_twin.traffic_generator import URLLCTrafficGenerator, BETrafficGenerator
from digital_twin.qos_engine import (
    finite_blocklength_error_prob, mec_processing_delay_violation,
    compute_be_throughput,
)

STATE_DIM = 10
ACTION_DIM = 2  # (radio_frac, compute_frac) for DDPG


class SlicingEnv:
    """Digital-twin environment for URLLC + BE slicing."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.state_dim = STATE_DIM
        self.action_dim = ACTION_DIM
        self.t = 0

    # ── reset / step ──────────────────────────────────────

    def reset(self) -> np.ndarray:
        self.ch_urllc = ChannelModel(URLLC_NUM_USERS, self.rng)
        self.ch_be = ChannelModel(BE_NUM_USERS, self.rng)
        self.tg_urllc = URLLCTrafficGenerator(URLLC_NUM_USERS, self.rng)
        self.tg_be = BETrafficGenerator(BE_NUM_USERS, self.rng)

        self.urllc_queue = np.zeros(URLLC_NUM_USERS)
        self.be_queue = np.zeros(BE_NUM_USERS)
        self.prev_action = np.array([0.5, 0.5])
        self.t = 0
        self.cumulative_urllc_loss = 0.0
        self.cumulative_urllc_pkts = 0
        self.cumulative_be_tput = 0.0
        return self._observe()

    def step(self, action: np.ndarray):
        """
        action: (2,) array with [radio_frac_urllc, compute_frac_urllc] ∈ [0,1].
        """
        radio_frac = float(np.clip(action[0], 0, 1))
        compute_frac = float(np.clip(action[1], 0, 1))

        n_rb_urllc = max(1, int(round(radio_frac * NUM_TOTAL_RBS)))
        n_rb_be = NUM_TOTAL_RBS - n_rb_urllc
        s_urllc = compute_frac * MEC_SERVER_RATE_CYCLES_S
        s_be = MEC_SERVER_RATE_CYCLES_S - s_urllc

        # ── channel ──
        self.ch_urllc.step()
        self.ch_be.step()
        snr_u = self.ch_urllc.get_snr_linear(n_rb_urllc).mean(axis=1)
        snr_b = self.ch_be.get_snr_linear(max(n_rb_be, 1)).mean(axis=1)

        # ── traffic ──
        arr_u = self.tg_urllc.generate()
        arr_b = self.tg_be.generate()
        self.urllc_queue += arr_u
        self.be_queue += arr_b

        # ── URLLC QoS (analytical) ──
        rbs_per_urllc = max(1, n_rb_urllc // max(URLLC_NUM_USERS, 1))
        eps_dec = finite_blocklength_error_prob(snr_u, rbs_per_urllc)

        workload_u = (URLLC_NUM_USERS * URLLC_ARRIVAL_PROB
                      * URLLC_PACKET_SIZE_BITS * TASK_COMPLEXITY_CYCLES_BIT)
        eps_mec = mec_processing_delay_violation(workload_u, s_urllc)

        eps_total = np.clip(eps_dec + eps_mec, 0, 1)
        avg_pkt_loss = float(eps_total.mean())

        n_pkts = (arr_u > 0).sum()
        self.cumulative_urllc_pkts += n_pkts
        self.cumulative_urllc_loss += avg_pkt_loss * n_pkts

        # ── BE throughput ──
        rbs_per_be = max(1, n_rb_be // max(BE_NUM_USERS, 1))
        be_rates = compute_be_throughput(snr_b, rbs_per_be)
        avg_be_tput = float(be_rates.mean())
        self.cumulative_be_tput += avg_be_tput

        # drain queues (simplified)
        served_u = np.minimum(self.urllc_queue,
                              URLLC_PACKET_SIZE_BITS * (1 - eps_total))
        self.urllc_queue = np.maximum(self.urllc_queue - served_u, 0)
        served_b = np.minimum(self.be_queue, be_rates * SLOT_DURATION_S)
        self.be_queue = np.maximum(self.be_queue - served_b, 0)

        # ── reward ──
        urllc_ok = float(avg_pkt_loss <= URLLC_MAX_PKT_LOSS_PROB)
        penalty = max(0, avg_pkt_loss - URLLC_MAX_PKT_LOSS_PROB) / URLLC_MAX_PKT_LOSS_PROB
        be_utility = np.log(1 + avg_be_tput / BE_MIN_THROUGHPUT_BPS)

        reward = W_URLLC * urllc_ok + W_BE * be_utility - W_PENALTY * penalty

        self.prev_action = np.array([radio_frac, compute_frac])
        self.t += 1
        done = self.t >= STEPS_PER_EPISODE

        info = {
            "urllc_pkt_loss": avg_pkt_loss,
            "be_throughput": avg_be_tput,
            "urllc_ok": urllc_ok,
        }
        return self._observe(), reward, done, info

    # ── helpers ────────────────────────────────────────────

    def _observe(self) -> np.ndarray:
        avg_gain_u = self.ch_urllc.get_large_scale_gain_db().mean()
        avg_gain_b = self.ch_be.get_large_scale_gain_db().mean()
        avg_q_u = self.urllc_queue.mean()
        avg_q_b = self.be_queue.mean()
        eps_run = (self.cumulative_urllc_loss /
                   max(self.cumulative_urllc_pkts, 1))
        tput_run = self.cumulative_be_tput / max(self.t, 1)

        state = np.array([
            self.prev_action[0],   # previous radio fraction
            self.prev_action[1],   # previous compute fraction
            avg_gain_u / 100,      # normalised
            avg_gain_b / 100,
            URLLC_ARRIVAL_PROB,
            BE_AVG_ARRIVAL_RATE_PKT_S * SLOT_DURATION_S,
            avg_q_u / 1e4,
            avg_q_b / 1e4,
            eps_run * 1e5,         # scaled pkt loss
            tput_run / 1e7,        # scaled throughput
        ], dtype=np.float32)
        return state
