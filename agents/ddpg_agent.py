"""DDPG agent — pure NumPy (no PyTorch)."""
import numpy as np
from configs.params import (
    ACTOR_LR, CRITIC_LR, SOFT_UPDATE_TAU, DISCOUNT_FACTOR,
    BATCH_SIZE, EXPLORATION_SIGMA, EXPLORATION_THETA,
)
from utils.replay_buffer import ReplayBuffer


class _MLP:
    """Minimal MLP with ReLU hiddens."""
    def __init__(self, sizes, rng, out_act="none"):
        self.W, self.b, self.out_act = [], [], out_act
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
        if self.out_act == "sigmoid":
            x = 1/(1+np.exp(-np.clip(x,-10,10)))
        return x

    def backward(self, g, lr):
        for i in reversed(range(len(self.W))):
            if i == len(self.W)-1 and self.out_act == "sigmoid":
                s = 1/(1+np.exp(-np.clip(self._c[i+1],-10,10)))
                g = g * s * (1-s)
            dW = self._c[i].T @ g / max(g.shape[0],1)
            db = g.mean(0)
            self.W[i] -= lr * np.clip(dW,-1,1)
            self.b[i] -= lr * np.clip(db,-1,1)
            if i > 0:
                g = (g @ self.W[i].T) * (self._c[i] > 0)

    def copy_from(self, o, tau=1.0):
        for sw,ow in zip(self.W, o.W): sw[:] = tau*ow + (1-tau)*sw
        for sb,ob in zip(self.b, o.b): sb[:] = tau*ob + (1-tau)*sb


class OUNoise:
    def __init__(self, dim, sigma=EXPLORATION_SIGMA, theta=EXPLORATION_THETA):
        self.dim, self.sigma, self.theta = dim, sigma, theta
        self.state = np.zeros(dim)
    def reset(self): self.state[:] = 0
    def sample(self):
        self.state += -self.theta*self.state + self.sigma*np.random.randn(self.dim)
        return self.state.copy()


class DDPGAgent:
    def __init__(self, state_dim, action_dim, seed=42):
        self.rng = np.random.default_rng(seed)
        self.action_dim = action_dim
        h = [state_dim, 128, 64, action_dim]
        self.actor = _MLP(h, self.rng, "sigmoid")
        self.actor_t = _MLP(h, self.rng, "sigmoid"); self.actor_t.copy_from(self.actor)
        hc = [state_dim+action_dim, 128, 64, 1]
        self.critic = _MLP(hc, self.rng)
        self.critic_t = _MLP(hc, self.rng); self.critic_t.copy_from(self.critic)
        self.buffer = ReplayBuffer(state_dim, action_dim)
        self.noise = OUNoise(action_dim)
        self.gamma, self.tau = DISCOUNT_FACTOR, SOFT_UPDATE_TAU

    def select_action(self, state, explore=True):
        a = self.actor.forward(state.reshape(1,-1)).flatten()
        if explore: a = a + self.noise.sample()
        return np.clip(a, 0, 1)

    def store(self, s, a, r, s2, done): self.buffer.add(s, a, r, s2, done)

    def train_step(self):
        if self.buffer.size < BATCH_SIZE: return {}
        s,a,r,s2,d = self.buffer.sample(BATCH_SIZE, self.rng)
        a2 = self.actor_t.forward(s2)
        q_next = self.critic_t.forward(np.concatenate([s2,a2],1))
        q_tgt = r[:,None] + self.gamma*(1-d[:,None])*q_next
        q_pred = self.critic.forward(np.concatenate([s,a],1))
        self.critic.backward(2*(q_pred-q_tgt)/BATCH_SIZE, CRITIC_LR)
        # actor
        ap = self.actor.forward(s)
        q_v = self.critic.forward(np.concatenate([s,ap],1))
        eps=1e-4; ag = np.zeros_like(ap)
        for j in range(self.action_dim):
            ap2=ap.copy(); ap2[:,j]+=eps
            ag[:,j] = -(self.critic.forward(np.concatenate([s,ap2],1))-q_v).flatten()/eps
        self.actor.backward(ag/BATCH_SIZE, ACTOR_LR)
        self.actor_t.copy_from(self.actor, self.tau)
        self.critic_t.copy_from(self.critic, self.tau)
        return {"critic_loss": float(np.mean((q_pred-q_tgt)**2))}

    def reset_noise(self): self.noise.reset()
