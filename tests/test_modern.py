import numpy as np

from hopfield.modern import ModernHopfield
from hopfield.patterns import random_bipolar_patterns, corrupt


def test_stored_patterns_are_fixed_points():
    rng = np.random.default_rng(0)
    P = random_bipolar_patterns(5, 40, rng)
    net = ModernHopfield(P, beta=10.0)
    for p in P:
        out = net.retrieve(p)
        assert np.allclose(out, p, atol=1e-6)


def test_energy_decreases_per_step():
    rng = np.random.default_rng(1)
    P = random_bipolar_patterns(8, 40, rng)
    net = ModernHopfield(P, beta=5.0)
    cue = corrupt(P[2], 0.3, rng)
    e = net.energy(cue)
    for _ in range(20):
        cue = net.step(cue)
        assert net.energy(cue) <= e + 1e-12
        e = net.energy(cue)


def test_softmax_is_stable_for_large_scores():
    xi = np.full(10, 1e4)
    net = ModernHopfield(random_bipolar_patterns(3, 10, np.random.default_rng(2)), beta=1.0)
    out = net.step(xi)
    assert np.isfinite(out).all()


def test_large_beta_approaches_nearest_pattern():
    rng = np.random.default_rng(3)
    P = random_bipolar_patterns(20, 64, rng)
    net = ModernHopfield(P, beta=50.0)
    cue = corrupt(P[7], 0.05, rng)
    out = net.step(cue)
    sims = P @ out
    assert int(np.argmax(sims)) == 7


def test_two_patterns_pulled_to_correct_one():
    rng = np.random.default_rng(5)
    P = random_bipolar_patterns(50, 100, rng)
    net = ModernHopfield(P, beta=5.0)
    for idx in [3, 17, 42]:
        cue = corrupt(P[idx], 0.15, rng)
        out = net.retrieve(cue)
        assert np.allclose(out, P[idx], atol=1e-6)
