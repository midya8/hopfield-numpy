import numpy as np


def _softmax(scores):
    """Row-wise softmax with the log-sum-exp shift for stability."""
    m = scores.max(axis=-1, keepdims=True)
    e = np.exp(scores - m)
    return e / e.sum(axis=-1, keepdims=True)


class ModernHopfield:
    """Modern (dense associative) Hopfield update.

    Stores continuous patterns as rows of P. The retrieval update is
        xi <- P^T softmax(beta P xi)
    which is the one-step descent rule for the energy
        E(xi) = -1/beta logsumexp(beta P xi) + 0.5 ||xi||^2 + const.
    With beta large it approaches a nearest-pattern lookup; with beta
    finite it is exactly the attention kernel with P as both keys and
    values.
    """

    def __init__(self, patterns, beta=5.0):
        self.P = np.asarray(patterns, dtype=float)
        self.beta = float(beta)

    def energy(self, xi):
        scores = self.beta * (self.P @ xi)
        m = scores.max()
        return float(-(np.log(np.exp(scores - m).sum()) + m) / self.beta + 0.5 * xi @ xi)

    def step(self, xi):
        scores = self.beta * (self.P @ xi)
        return self.P.T @ _softmax(scores[None, :])[0]

    def retrieve(self, cue, max_iters=100, tol=1e-10):
        """Iterate the update until it stops moving."""
        xi = np.asarray(cue, dtype=float).copy()
        prev = self.energy(xi)
        for _ in range(max_iters):
            xi_new = self.step(xi)
            cur = self.energy(xi_new)
            if np.abs(xi_new - xi).max() < tol:
                return xi_new
            xi, prev = xi_new, cur
        return xi
