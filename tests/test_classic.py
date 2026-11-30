import numpy as np

from hopfield.classic import ClassicHopfield
from hopfield.patterns import random_bipolar_patterns, corrupt


def test_stored_patterns_are_fixed_points():
    rng = np.random.default_rng(0)
    P = random_bipolar_patterns(10, 100, rng)
    net = ClassicHopfield(P)
    for p in P:
        assert net.is_fixed_point(p)


def test_energy_never_increases_under_async_updates():
    rng = np.random.default_rng(1)
    P = random_bipolar_patterns(5, 60, rng)
    net = ClassicHopfield(P)
    for seed in range(5):
        cue = corrupt(P[seed % 5], 0.2, np.random.default_rng(100 + seed))
        _, energies = net.retrieve(cue, rng=np.random.default_rng(seed), track_energy=True)
        diffs = np.diff(energies)
        assert diffs.max() <= 1e-12


def test_retrieval_recovers_mildly_corrupted_pattern():
    rng = np.random.default_rng(2)
    P = random_bipolar_patterns(3, 200, rng)
    net = ClassicHopfield(P)
    cue = corrupt(P[1], 0.1, rng)
    out = net.retrieve(cue, rng=np.random.default_rng(3))
    assert np.array_equal(out, P[1])


def test_weights_symmetric_zero_diagonal():
    rng = np.random.default_rng(4)
    P = random_bipolar_patterns(8, 50, rng)
    net = ClassicHopfield(P)
    assert np.allclose(net.W, net.W.T)
    assert np.allclose(np.diag(net.W), 0.0)
