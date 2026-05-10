from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .environment import RoutingState


class RLAgent(ABC):
    """Base class for RL-based routing agents."""

    def __init__(self, n_states: int, n_actions: int, learning_rate: float = 0.01,
                 discount: float = 0.95, epsilon: float = 0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.rng = np.random.default_rng()

    @abstractmethod
    def select_action(self, state: RoutingState) -> int:
        ...

    @abstractmethod
    def learn(self, state: RoutingState, action: int, reward: float,
              next_state: RoutingState, done: bool) -> None:
        ...

    def decay_epsilon(self, factor: float = 0.999, min_eps: float = 0.01) -> None:
        self.epsilon = max(self.epsilon * factor, min_eps)
