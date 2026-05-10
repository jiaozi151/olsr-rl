from collections import deque

import numpy as np

from .agent import RLAgent
from .environment import RoutingState


class DQNAgent(RLAgent):
    """
    Deep Q-Network agent for routing decisions.

    Uses a simple feed-forward neural network to approximate Q-values.
    """

    def __init__(self, state_dim: int, n_actions: int, learning_rate: float = 0.001,
                 discount: float = 0.95, epsilon: float = 1.0):
        super().__init__(state_dim, n_actions, learning_rate, discount, epsilon)
        self.state_dim = state_dim
        self.memory: deque = deque(maxlen=10000)
        self.batch_size: int = 64
        self._build_network()

    def _build_network(self) -> None:
        """Simple MLP for Q-value approximation (no deep learning framework required)."""
        rng = np.random.default_rng(42)
        scale = np.sqrt(2.0 / self.state_dim)
        self.W1 = rng.normal(0, scale, (self.state_dim, 128))
        self.b1 = np.zeros(128)
        self.W2 = rng.normal(0, scale / np.sqrt(2), (128, 128))
        self.b2 = np.zeros(128)
        self.W3 = rng.normal(0, scale / np.sqrt(2), (128, self.n_actions))
        self.b3 = np.zeros(self.n_actions)

    def _forward(self, x: np.ndarray) -> np.ndarray:
        x = np.maximum(0, x @ self.W1 + self.b1)  # ReLU
        x = np.maximum(0, x @ self.W2 + self.b2)  # ReLU
        return x @ self.W3 + self.b3

    def _state_to_vector(self, state: RoutingState) -> np.ndarray:
        vec = np.zeros(self.state_dim, dtype=np.float32)
        vec[0] = state.queue_length / 100.0
        vec[1] = state.neighbor_count / 50.0
        vec[2] = state.position[0] / 1000.0
        vec[3] = state.position[1] / 1000.0
        vec[4] = state.position[2] / 100.0
        return vec

    def select_action(self, state: RoutingState) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.n_actions)
        s = self._state_to_vector(state)
        return int(np.argmax(self._forward(s)))

    def learn(self, state: RoutingState, action: int, reward: float,
              next_state: RoutingState, done: bool) -> None:
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) < self.batch_size:
            return
        self._replay()

    def _replay(self) -> None:
        indices = self.rng.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]

        for state, action, reward, next_state, done in batch:
            s = self._state_to_vector(state)
            ns = self._state_to_vector(next_state)

            q_vals = self._forward(s)
            target = reward
            if not done:
                target += self.gamma * np.max(self._forward(ns))

            td = target - q_vals[action]
            # Backprop through three-layer MLP
            h1 = np.maximum(0, s @ self.W1 + self.b1)
            h2 = np.maximum(0, h1 @ self.W2 + self.b2)

            d3 = np.zeros(self.n_actions)
            d3[action] = td * self.lr
            self.W3 += np.outer(h2, d3)
            self.b3 += d3

            d2 = (d3 @ self.W3.T) * (h2 > 0)
            self.W2 += np.outer(h1, d2)
            self.b2 += d2

            d1 = (d2 @ self.W2.T) * (h1 > 0)
            self.W1 += np.outer(s, d1)
            self.b1 += d1
