"""
QoS evaluation engine — analytical models for URLLC reliability
and BE throughput (She2021 / Dong2019 / Gu2021).
"""

import numpy as np
from scipy.stats import norm
from configs.params import (
    BANDWIDTH_PER_RB_HZ, SLOT_DURATION_S, URLLC_PACKET_SIZE_BITS,
    URLLC_MAX_PKT_LOSS_PROB, URLLC_MAX_DELAY_SLOTS,
    MEC_SERVER_RATE_CYCLES_S, TASK_COMPLEXITY_CYCLES_BIT,
)


def finite_blocklength_error_prob(snr_linear: np.ndarray,
                                  num_rbs: int,
                                  packet_bits: int = URLLC_PACKET_SIZE_BITS
                                  ) -> np.ndarray:
    """
    Decoding error probability in the finite-blocklength regime
    (Polyanskiy 2010 / She2021 Eq. 3 / Gu2021 Eq. 11).

    Parameters
    ----------
    snr_linear : (num_users,) average SNR per user (linear).
    num_rbs    : RBs allocated to the user.
    packet_bits: bits per packet.

    Returns
    -------
    eps_c : (num_users,) decoding error probability per user.
    """
    if num_rbs <= 0:
        return np.ones_like(snr_linear)

    W = BANDWIDTH_PER_RB_HZ * num_rbs
    blocklength = SLOT_DURATION_S * W          # L_B symbols

    snr = np.maximum(snr_linear, 1e-10)
    capacity = np.log2(1 + snr)                # bits/symbol
    dispersion = 1 - 1.0 / (1 + snr) ** 2     # channel dispersion V

    rate_needed = packet_bits / blocklength     # bits/symbol

    arg = np.sqrt(blocklength / np.maximum(dispersion, 1e-12)) * (
        capacity - rate_needed
    ) / np.log(2)

    eps_c = norm.sf(arg)                        # Q-function
    return np.clip(eps_c, 0, 1)


def mec_processing_delay_violation(workload: float,
                                   compute_alloc: float,
                                   packet_bits: int = URLLC_PACKET_SIZE_BITS
                                   ) -> float:
    """
    PS-server processing delay violation probability (Dong2019 Eq. 9).

    Parameters
    ----------
    workload      : total arrival rate × cycles per packet into this slice.
    compute_alloc : CPU cycles/s allocated to the slice.

    Returns
    -------
    eps_mc : processing delay violation probability.
    """
    if compute_alloc <= 0:
        return 1.0
    rho = workload / compute_alloc
    rho = min(rho, 0.9999)

    c_u = TASK_COMPLEXITY_CYCLES_BIT * packet_bits
    D_mc = URLLC_MAX_DELAY_SLOTS - 1           # slots available for processing
    exponent = max((compute_alloc * D_mc * SLOT_DURATION_S) / c_u - 1, 0)
    eps_mc = rho ** exponent
    return float(np.clip(eps_mc, 0, 1))


def compute_be_throughput(snr_linear: np.ndarray,
                          num_rbs_per_user: int) -> np.ndarray:
    """
    Shannon capacity (long codewords) for BE users.

    Parameters
    ----------
    snr_linear       : (num_users,) average SNR.
    num_rbs_per_user : PRBs per BE user.

    Returns
    -------
    throughput : (num_users,) achievable rate in bits/s.
    """
    if num_rbs_per_user <= 0:
        return np.zeros_like(snr_linear)
    W = BANDWIDTH_PER_RB_HZ * num_rbs_per_user
    return W * np.log2(1 + np.maximum(snr_linear, 1e-10))
