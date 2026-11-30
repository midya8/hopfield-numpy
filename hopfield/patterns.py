import numpy as np


def random_bipolar_patterns(n_patterns, dim, rng):
    """Uniform random {-1, +1} patterns, one row per pattern."""
    return rng.choice(np.array([-1.0, 1.0]), size=(n_patterns, dim))


def corrupt(patterns, flip_rate, rng):
    """Flip a fraction of bits of each row independently."""
    flips = rng.random(patterns.shape) < flip_rate
    out = patterns.copy()
    out[flips] = -out[flips]
    return out
