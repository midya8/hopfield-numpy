"""Measured capacity experiments for hopfield-numpy."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from hopfield.classic import ClassicHopfield
from hopfield.modern import ModernHopfield
from hopfield.patterns import random_bipolar_patterns, corrupt

DIM = 100
TRIALS = 30
FLIP = 0.15
results = {}


def classic_success(P, idx, cue, seed):
    net = ClassicHopfield(P)
    out = net.retrieve(cue, max_sweeps=100, rng=np.random.default_rng(seed))
    if np.array_equal(out, P[idx]):
        return "correct"
    if any(np.array_equal(out, p) for p in P):
        return "wrong_stored"
    return "spurious"


# 1. Classic capacity: success rate vs load alpha = M/d.
loads = [0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.30]
classic = []
for alpha in loads:
    M = int(alpha * DIM)
    counts = {"correct": 0, "wrong_stored": 0, "spurious": 0}
    for t in range(TRIALS):
        rng = np.random.default_rng(1000 * int(alpha * 100) + t)
        P = random_bipolar_patterns(M, DIM, rng)
        idx = t % M
        cue = corrupt(P[idx], FLIP, rng)
        counts[classic_success(P, idx, cue, t)] += 1
    classic.append({
        "alpha": alpha, "M": M,
        "correct": counts["correct"] / TRIALS,
        "wrong_stored": counts["wrong_stored"] / TRIALS,
        "spurious": counts["spurious"] / TRIALS,
    })
results["classic_capacity"] = {"dim": DIM, "flip_rate": FLIP, "trials": TRIALS, "sweep": classic}


# 2. Modern capacity: success rate vs M (alpha up to 100), beta sweep.
modern = []
for M in [10, 50, 100, 500, 1000, 5000, 10000]:
    for beta in [2.0, 5.0, 10.0]:
        ok = 0
        for t in range(TRIALS):
            rng = np.random.default_rng(M + int(beta * 10) + t)
            P = random_bipolar_patterns(M, DIM, rng)
            idx = t % M
            cue = corrupt(P[idx], FLIP, rng)
            net = ModernHopfield(P, beta=beta)
            out = net.retrieve(cue, max_iters=50)
            sims = P @ out
            if int(np.argmax(sims)) == idx and np.abs(out - P[idx]).max() < 0.05:
                ok += 1
        modern.append({"M": M, "alpha": round(M / DIM, 2), "beta": beta, "correct": ok / TRIALS})
results["modern_capacity"] = {"dim": DIM, "flip_rate": FLIP, "trials": TRIALS, "sweep": modern}


# 3. Convergence speed of the modern update, and the nearest-neighbor limit.
conv = []
rng = np.random.default_rng(7)
P = random_bipolar_patterns(500, DIM, rng)
for beta in [2.0, 5.0, 10.0, 50.0]:
    iters = []
    for t in range(20):
        cue = corrupt(P[t], FLIP, rng)
        net = ModernHopfield(P, beta=beta)
        xi = cue.copy()
        n = 0
        for _ in range(50):
            n += 1
            new = net.step(xi)
            if np.abs(new - xi).max() < 1e-10:
                break
            xi = new
        iters.append(n)
    exact = 0
    for t in range(20):
        cue = corrupt(P[t], FLIP, rng)
        out = net.retrieve(cue)
        if np.allclose(out, P[t], atol=1e-6):
            exact += 1
    conv.append({"beta": beta, "mean_iters": round(float(np.mean(iters)), 2),
                 "exact_fixed_point_rate": exact / 20})
results["modern_convergence"] = conv


# 4. Figure: success vs load, classic vs modern (beta = 5), log x-axis.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
cl = results["classic_capacity"]["sweep"]
ax.plot([c["alpha"] for c in cl], [c["correct"] for c in cl], "o-", color="#c0392b", label="classic Hopfield")
mo = [m for m in results["modern_capacity"]["sweep"] if m["beta"] == 5.0]
ax.plot([m["alpha"] for m in mo], [m["correct"] for m in mo], "s-", color="#1a6faf", label="modern Hopfield, beta = 5")
ax.set_xscale("log")
ax.set_xlabel("load alpha = M / dim")
ax.set_ylabel("retrieval success rate")
ax.set_ylim(-0.02, 1.02)
ax.axvline(0.138, color="gray", lw=1, ls="--")
ax.text(0.14, 0.06, "classic capacity 0.138", fontsize=8, color="gray")
ax.legend(fontsize=9)
ax.set_title(f"Retrieval from 15%-corrupted cues, dim = {DIM}", fontsize=10)
fig.tight_layout()
fig.savefig("assets/capacity.png")

with open("assets/results.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
