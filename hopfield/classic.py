import numpy as np


class ClassicHopfield:
    """Hopfield network with Hebbian weights on {-1, +1} states.

    W = sum_mu mu mu^T / dim with a zero diagonal, updated asynchronously
    one bit at a time: s_i <- sign((W s)_i), with the update order fixed
    per retrieval so runs are reproducible.
    """

    def __init__(self, patterns):
        P = np.asarray(patterns, dtype=float)
        self.dim = P.shape[1]
        W = P.T @ P / self.dim
        np.fill_diagonal(W, 0.0)
        self.W = W

    def energy(self, s):
        return -0.5 * float(s @ self.W @ s)

    def retrieve(self, cue, max_sweeps=200, rng=None, track_energy=False):
        """Asynchronous updates in a fixed random order until stable."""
        rng = rng or np.random.default_rng(0)
        s = np.asarray(cue, dtype=float).copy()
        order = rng.permutation(self.dim)
        energies = [self.energy(s)] if track_energy else None
        for _ in range(max_sweeps):
            changed = False
            for i in order:
                h = self.W[i] @ s
                new = 1.0 if h >= 0 else -1.0
                if new != s[i]:
                    s[i] = new
                    changed = True
            if track_energy:
                energies.append(self.energy(s))
            if not changed:
                break
        return (s, energies) if track_energy else s

    def is_fixed_point(self, s):
        return np.all(np.sign(self.W @ s + 1e-12) == np.sign(s))
