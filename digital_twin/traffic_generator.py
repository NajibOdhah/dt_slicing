"""Traffic generators for URLLC (Bernoulli) and BE (Poisson) slices."""

import numpy as np
from configs.params import (
    URLLC_ARRIVAL_PROB, URLLC_PACKET_SIZE_BITS,
    BE_AVG_ARRIVAL_RATE_PKT_S, BE_AVG_PACKET_SIZE_BITS, SLOT_DURATION_S,
)


class URLLCTrafficGenerator:
    """Bernoulli arrivals, fixed packet size (Gu2021 / Dong2019)."""

    def __init__(self, num_users: int, rng: np.random.Generator):
        self.num_users = num_users
        self.rng = rng

    def generate(self) -> np.ndarray:
        """Returns (num_users,) array: bits arrived this slot (0 or pkt_size)."""
        arrivals = self.rng.random(self.num_users) < URLLC_ARRIVAL_PROB
        return arrivals.astype(float) * URLLC_PACKET_SIZE_BITS


class BETrafficGenerator:
    """Poisson arrivals, exponential packet size (Dong2019)."""

    def __init__(self, num_users: int, rng: np.random.Generator):
        self.num_users = num_users
        self.rng = rng
        self.arrival_rate_per_slot = BE_AVG_ARRIVAL_RATE_PKT_S * SLOT_DURATION_S

    def generate(self) -> np.ndarray:
        """Returns (num_users,) array: total bits arrived this slot."""
        num_pkts = self.rng.poisson(self.arrival_rate_per_slot, self.num_users)
        pkt_bits = self.rng.exponential(BE_AVG_PACKET_SIZE_BITS,
                                        (self.num_users,))
        return num_pkts * pkt_bits
