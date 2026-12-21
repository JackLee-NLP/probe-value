from .core import Role


class GreedyPolicy:
    def choose(self, belief, actions, remaining, v0, **_):
        z = [
            (v0(belief, a.prompt_hashes[0]), a.id)
            for a in actions
            if a.role == Role.EDIT and a.cost <= remaining and a.prompt_hashes
        ]
        return max(z)[1] if z else None


class UncertaintyPolicy:
    """Repaired: scores both probes and edits, cost-normalized.

    Default behavior (score_both_roles=True, cost_normalize=True) matches
    the "repaired uncertainty sampler" required by Phase 0.
    For the original probes-only baseline, set score_both_roles=False.
    """

    def __init__(self, ig_fn, score_both_roles=True, cost_normalize=True):
        self.ig_fn = ig_fn
        self.score_both_roles = score_both_roles
        self.cost_normalize = cost_normalize

    def choose(self, belief, actions, remaining, **kwargs):
        allowed_roles = (
            {Role.PROBE, Role.EDIT} if self.score_both_roles else {Role.PROBE}
        )
        candidates = [
            a for a in actions
            if a.role in allowed_roles and a.cost <= remaining
        ]
        if not candidates:
            return None

        scored = []
        for a in candidates:
            score = self.ig_fn(belief, a) or 0.0
            if self.cost_normalize:
                score = score / max(a.cost, 1)
            scored.append((score, a.id))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored[0][1]


class NoProbePolicy(GreedyPolicy):
    def __init__(self, categories):
        self.categories = categories

    def choose(self, belief, actions, remaining, v0, **k):
        return super().choose(
            belief,
            [a for a in actions if a.id in self.categories],
            remaining,
            v0,
        )


class BudgetAPOSlicingPolicy(GreedyPolicy):
    def __init__(self, batch_size, noise_estimate):
        self.batch_size = batch_size
        self.noise = noise_estimate