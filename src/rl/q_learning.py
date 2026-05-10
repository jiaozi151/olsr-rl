import numpy as np

from .agent import RLAgent
from .environment import RoutingState


class QLearningAgent(RLAgent):
    """Tabular Q-Learning agent for routing decisions."""

    def __init__(self, n_states: int, n_actions: int, learning_rate: float = 0.1,
                 discount: float = 0.95, epsilon: float = 0.1):
        super().__init__(n_states, n_actions, learning_rate, discount, epsilon)
        self.q_table: np.ndarray = np.zeros((n_states, n_actions))
        self._state_index: dict[int, int] = {}  # node_id -> discretized state index

    def select_action(self, state: RoutingState) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.n_actions)
        s_idx = self._get_state_idx(state)
        return int(np.argmax(self.q_table[s_idx]))

    def learn(self, state: RoutingState, action: int, reward: float,
              next_state: RoutingState, done: bool) -> None:
        s = self._get_state_idx(state)
        ns = self._get_state_idx(next_state)

        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[ns])

        self.q_table[s, action] += self.lr * (target - self.q_table[s, action])

    def _get_state_idx(self, state: RoutingState) -> int:
        """Simple discretization: hash node_id as state index."""
        sid = hash(state.node_id) % self.n_states
        self._state_index[state.node_id] = sid
        return sid
