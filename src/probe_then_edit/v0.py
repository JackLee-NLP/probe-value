class V0Estimator:
    def __init__(self, store, registry, min_empirical_evals=20, prefer_empirical_when_available=True):
        self.store = store
        self.registry = registry
        self.min_n = min_empirical_evals
        self.prefer = prefer_empirical_when_available
        self.total = self.disagree = 0

    def posterior_mean(self, b, h):
        """公開的後驗均值，供 planner 的 MC 展開使用。"""
        if b is None:
            return 0.5
        p = self.registry.get(h)
        names = tuple(n for n in b.names if n != '_difficulty')
        x = p.feature_vector(names)
        x = list(x) + ([0.] if '_difficulty' in b.names else [])
        return float(b.predict_proba([x])[0])

    def __call__(self, b, h):
        self.total += 1
        post = self.posterior_mean(b, h)
        s = self.store.stats()
        if self.prefer and h in s and s[h]['n'] >= self.min_n:
            emp = s[h]['mean']
            self.disagree += abs(emp - post) > .1
            return emp
        return post

    def best_prompt_hash(self, b):
        hs = list(self.registry.prompts)
        return min(hs, key=lambda h: (-self(b, h), h)) if hs else None

    @property
    def empirical_vs_posterior_disagreement_rate(self):
        return self.disagree / max(1, self.total)