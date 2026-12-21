"""Beta-Bernoulli belief, vectorized over N episodes."""

import numpy as np


class BetaBernoulliBelief:
    def __init__(self, n_episodes: int, n_prompts: int,
                 alpha_0: float = 1.0, beta_0: float = 1.0):
        self.n_episodes = n_episodes
        self.n_prompts = n_prompts
        self.alpha = np.full((n_episodes, n_prompts), alpha_0, dtype=np.float64)
        self.beta = np.full((n_episodes, n_prompts), beta_0, dtype=np.float64)

    def update_subset(self, ep_indices: np.ndarray, prompt_idx: int,
                      n_succ: np.ndarray, n_fail: np.ndarray):
        """Update (episodes in ep_indices, prompt_idx) with counts."""
        self.alpha[ep_indices, prompt_idx] += n_succ
        self.beta[ep_indices, prompt_idx] += n_fail

    def mean(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)

    def variance(self) -> np.ndarray:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1))
