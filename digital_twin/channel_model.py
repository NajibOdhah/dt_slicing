"""Channel model: path loss, shadowing, small-scale fading (Rician)."""

import numpy as np
from configs.params import (
    PATHLOSS_A, PATHLOSS_B, SHADOW_STD_DB,
    RICIAN_K_FACTOR, CELL_RADIUS_M, USER_SPEED_M_S,
    SLOT_DURATION_S, NOISE_PSD_DBM_HZ, BANDWIDTH_PER_RB_HZ,
    BS_TX_PSD_DBM_HZ,
)


class ChannelModel:
    """Generates per-user, per-RB channel gains each slot."""

    def __init__(self, num_users: int, rng: np.random.Generator):
        self.num_users = num_users
        self.rng = rng
        # initial random positions (polar)
        self.distances = rng.uniform(10, CELL_RADIUS_M, num_users)
        self.angles = rng.uniform(0, 2 * np.pi, num_users)
        # shadow fading per user (quasi-static)
        self.shadow_db = rng.normal(0, SHADOW_STD_DB, num_users)

    def step(self):
        """Advance users by one slot (random walk)."""
        displacement = USER_SPEED_M_S * SLOT_DURATION_S
        self.distances += self.rng.normal(0, displacement, self.num_users)
        self.distances = np.clip(self.distances, 10, CELL_RADIUS_M)

    def get_large_scale_gain_db(self) -> np.ndarray:
        """Path loss + shadow fading [dB], shape (num_users,)."""
        pl = PATHLOSS_A + PATHLOSS_B * np.log10(self.distances)
        return -(pl + self.shadow_db)

    def get_channel_gains(self, num_rbs: int) -> np.ndarray:
        """
        Total linear channel gain per user per RB.
        Returns shape (num_users, num_rbs).
        """
        large_scale_db = self.get_large_scale_gain_db()  # (U,)
        large_scale_lin = 10 ** (large_scale_db / 10.0)

        # Rician small-scale fading per RB
        K = RICIAN_K_FACTOR
        los = np.sqrt(K / (1 + K))
        nlos_std = np.sqrt(1 / (2 * (1 + K)))
        h = (los
             + nlos_std * self.rng.normal(size=(self.num_users, num_rbs))
             + 1j * nlos_std * self.rng.normal(size=(self.num_users, num_rbs)))
        small_scale = np.abs(h) ** 2  # (U, num_rbs)

        return large_scale_lin[:, None] * small_scale

    def get_snr_linear(self, num_rbs: int) -> np.ndarray:
        """SNR per user per RB (linear), shape (num_users, num_rbs)."""
        gains = self.get_channel_gains(num_rbs)
        noise_lin = 10 ** (NOISE_PSD_DBM_HZ / 10) * 1e-3 * BANDWIDTH_PER_RB_HZ
        tx_power = 10 ** (BS_TX_PSD_DBM_HZ / 10) * 1e-3 * BANDWIDTH_PER_RB_HZ
        return gains * tx_power / noise_lin
