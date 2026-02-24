"""DQN agent — pure NumPy (no PyTorch)."""
import numpy as np
from configs.params import (
    DQN_LR, DISCOUNT_FACTOR, BATCH_SIZE, SOFT_UPDATE_TAU,
    EPSILON_START, EPSILON_END, EPSILON_DECAY,
    DQN_RADIO_LEVELS, DQN_COMPUTE_LEVELS,
)
from utils.replay_buffer import ReplayBuffer


def _build_action_table():
    r = np.linspace(0.1, 0.9, DQN_RADIO_LEVELS)
    c = np.linspace(0.1, 0.9, DQN_COMPUTE_LEVELS)
    return np.array(np.meshgrid(r, c)).T.reshape(-1, 2).astype(np.float32)


class _MLP:
    """Minimal MLP with ReLU hiddens."""
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i in range(len(sizes)-1):
            sc = np.sqrt(2.0/sizes[i])
            self.W.append(rng.normal(0, sc, (sizes[i], sizes[i+1])).astype(np.float32))
            self.b.append(np.zeros(sizes[i+1], dtype=np.float32))

    def forward(self, x):
        self._c = [x]
        for i,(w,b) in enumerate(zip(self.W, self.b)):
            x = x @ w + b
            if i < len(self.W)-1: x = np.maximum(x, 0)
            self._c.append(x.copy())
        return x

    def backward(self, g, lr):
        for i in reversed(range(len(self.W))):
            dW = self._c[i].T @ g / max(g.shape[0],1)
            db = g.mean(0)
            self.W[i] -= lr * np.clip(dW,-1,1)
            self.b[i] -= lr * np.clip(db,-1,1)
            if i > 0:
                g = (g @ self.W[i].T) * (self._c[i] > 0)

    def copy_from(self, o, tau=1.0):
        for sw,ow in zip(self.W, o.W): sw[:] = tau*ow + (1-tau)*sw
        for sb,ob in zip(self.b, o.b): sb[:] = tau*ob + (1-tau)*sb


class DQNAgent:
    def __init__(self, state_dim, seed=42):
        self.rng = np.random.default_rng(seed)
        self.action_table = _build_action_table()
        self.num_actions = len(self.action_table)
        self.action_dim = 1

        h = [state_dim, 128, 64, self.num_actions]
        self.q_net = _MLP(h, self.rng)
        self.q_tgt = _MLP(h, self.rng); self.q_tgt.copy_from(self.q_net)
        self.buffer = ReplayBuffer(state_dim, action_dim=1)
        self.gamma, self.tau = DISCOUNT_FACTOR, SOFT_UPDATE_TAU
        self.epsilon = EPSILON_START
        self._last_idx = 0

    def select_action(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            idx = self.rng.integers(0, self.num_actions)
        else:
            q = self.q_net.forward(state.reshape(1,-1)).flatten()
            idx = int(np.argmax(q))
        self._last_idx = idx
        return self.action_table[idx].copy()

    def store(self, s, a, r, s2, done):
        self.buffer.add(s, np.array([self._last_idx], dtype=np.float32), r, s2, done)

    def train_step(self):
        if self.buffer.size < BATCH_SIZE: return {}
        s, ai, r, s2, d = self.buffer.sample(BATCH_SIZE, self.rng)
        idx = ai[:,0].astype(int)

        q_all = self.q_net.forward(s)                    # (B, num_actions)
        q_pred = q_all[np.arange(BATCH_SIZE), idx]       # (B,)

        q_next = self.q_tgt.forward(s2).max(axis=1)      # (B,)
        q_target = r + self.gamma * (1-d) * q_next

        # gradient: only for chosen actions
        grad = np.zeros_like(q_all)
        grad[np.arange(BATCH_SIZE), idx] = 2*(q_pred - q_target)/BATCH_SIZE
        self.q_net.backward(grad, DQN_LR)
        self.q_tgt.copy_from(self.q_net, self.tau)
        return {"q_loss": float(np.mean((q_pred-q_target)**2))}

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def reset_noise(self): pass
