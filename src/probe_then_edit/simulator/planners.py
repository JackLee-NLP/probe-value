"""Synthetic myopic and two-step planners used by behavioral-control tests."""

from abc import ABC, abstractmethod

import numpy as np


class BasePlanner(ABC):
    def __init__(self, edit_indices, probe_indices, probe_cost,
                 n_examples_probe, n_examples_edit, M, gt_accs):
        self.edit_indices = list(edit_indices)
        self.probe_indices = probe_indices
        self.probe_cost = int(probe_cost)
        self.n_examples_probe = int(n_examples_probe)
        self.n_examples_edit = int(n_examples_edit)
        self.M = int(M)
        self.gt_accs = gt_accs

    @abstractmethod
    def choose(self, belief, remaining_budget, rng):
        pass

    def _mc_observations(self, belief, prompt_idxs, rng):
        """Return (succ, fail), each [n_ep, M, n_p]."""
        n_ep = belief.n_episodes
        n_p = len(prompt_idxs)
        a = belief.alpha[:, prompt_idxs][:, None, :]
        b = belief.beta[:, prompt_idxs][:, None, :]
        probs = rng.beta(np.broadcast_to(a, (n_ep, self.M, n_p)),
                         np.broadcast_to(b, (n_ep, self.M, n_p)))
        succ = rng.binomial(self.n_examples_probe, probs)
        return succ, self.n_examples_probe - succ

    def _terminal_value(self, means):
        all_cand = [0, 1] + self.edit_indices
        return means[:, all_cand].max(axis=1)


class MyopicPlanner(BasePlanner):
    def choose(self, belief, remaining_budget, rng):
        means = belief.mean()
        n_ep = belief.n_episodes
        edit_means = means[:, self.edit_indices]
        direct_best = edit_means.max(axis=1)
        direct_best_idx = np.argmax(edit_means, axis=1)

        best_probe = [None] * n_ep
        best_val = direct_best.copy()

        for name, probe_prompts in self.probe_indices.items():
            can = remaining_budget >= self.probe_cost
            if not can.any():
                continue
            succ, fail = self._mc_observations(belief, probe_prompts, rng)
            local = np.broadcast_to(
                edit_means[:, None, :], (n_ep, self.M, len(self.edit_indices))
            ).copy()
            for j, p in enumerate(probe_prompts):
                if p not in self.edit_indices:
                    continue
                k = self.edit_indices.index(p)
                a_new = belief.alpha[:, p][:, None] + succ[:, :, j]
                b_new = belief.beta[:, p][:, None] + fail[:, :, j]
                local[:, :, k] = a_new / (a_new + b_new)
            post_values = local.max(axis=2)

            probe_val = post_values.mean(axis=1)
            mask = can & (probe_val > best_val + 1e-6)
            for i in np.where(mask)[0]:
                best_val[i] = probe_val[i]
                best_probe[i] = name

        return [
            ('probe', best_probe[i], self.probe_indices[best_probe[i]])
            if best_probe[i] is not None
            else ('edit', self.edit_indices[int(direct_best_idx[i])])
            for i in range(n_ep)
        ]


class TVOIPlanner(BasePlanner):
    def __init__(self, *args, terminal_shortlist_k=3, snr_min=0.3,
                 min_improvement=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.terminal_k = int(terminal_shortlist_k)
        self.snr_min = float(snr_min)
        self.min_improvement = float(min_improvement)

    def choose(self, belief, remaining_budget, rng):
        means = belief.mean()
        n_ep = belief.n_episodes
        baseline_value = self._terminal_value(means)
        all_cand = [0, 1] + self.edit_indices

        best_probe = [None] * n_ep
        best_improvement = np.zeros(n_ep)

        for name, probe_prompts in self.probe_indices.items():
            can = remaining_budget >= self.probe_cost
            if not can.any():
                continue
            succ, fail = self._mc_observations(belief, probe_prompts, rng)

            local = np.broadcast_to(
                means[:, all_cand][:, None, :],
                (n_ep, self.M, len(all_cand))
            ).copy()
            for j, p in enumerate(probe_prompts):
                if p not in self.edit_indices:
                    continue
                k = self.edit_indices.index(p)
                a_new = belief.alpha[:, p][:, None] + succ[:, :, j]
                b_new = belief.beta[:, p][:, None] + fail[:, :, j]
                local[:, :, 2 + k] = a_new / (a_new + b_new)

            terminal_vals = local.max(axis=2)
            probe_expected = terminal_vals.mean(axis=1)
            probe_std = terminal_vals.std(axis=1) / np.sqrt(self.M) + 1e-8
            improvement = probe_expected - baseline_value
            snr = improvement / probe_std

            mask = (can & (snr > self.snr_min) &
                    (improvement > self.min_improvement) &
                    (improvement > best_improvement + 1e-9))
            for i in np.where(mask)[0]:
                best_improvement[i] = improvement[i]
                best_probe[i] = name

        edit_means = means[:, self.edit_indices]
        direct_best_idx = np.argmax(edit_means, axis=1)
        return [
            ('probe', best_probe[i], self.probe_indices[best_probe[i]])
            if best_probe[i] is not None
            else ('edit', self.edit_indices[int(direct_best_idx[i])])
            for i in range(n_ep)
        ]
