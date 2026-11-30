# hopfield-numpy

Classic and modern Hopfield networks from scratch in NumPy, measured on the one number that separates them: how many patterns a network of a given size can store and still retrieve from a corrupted cue.

The classic network keeps d^2 Hebbian weights and flips one bit at a time. The modern network (the dense associative memory of Ramsauer et al., 2020) stores the patterns as a matrix and retrieves with the update

```
xi <- P^T softmax(beta P xi)
```

which is one step of descent on an energy whose logsumexp term is exactly the attention kernel, with the patterns playing the roles of keys and values at once.

## Results

**Classic capacity.** 100 units, cues with 15% of bits flipped, 30 trials per load:

| load alpha = M/d | retrieval success | converged to a spurious state |
| --- | --- | --- |
| 0.08 | 1.00 | 0.00 |
| 0.10 | 0.90 | 0.10 |
| 0.14 | 0.73 | 0.27 |
| 0.16 | 0.53 | 0.47 |
| 0.20 | 0.10 | 0.90 |
| 0.25 | 0.00 | 1.00 |

The knee sits where Hopfield's analysis says it should, near alpha = 0.138. One detail worth noticing: at every load, failures converge to spurious mixed states, never to a different stored pattern. Past capacity the network does not misfile memories, it invents new ones.

**Modern capacity.** Same dim, same cues, same protocol:

| M (alpha) | success, beta = 2 | beta = 5 | beta = 10 |
| --- | --- | --- | --- |
| 100 (1) | 1.00 | 1.00 | 1.00 |
| 1000 (10) | 1.00 | 1.00 | 1.00 |
| 10000 (100) | 1.00 | 1.00 | 1.00 |

Perfect retrieval three decades past the classic wall, with a mean of 2 update iterations to converge at every beta tested. With 15% corruption the corrupted pattern still outscores its 9,999 random rivals by a wide margin, so the softmax picks it out in one step and the second step is cleanup.

![Retrieval success vs load, classic vs modern](assets/capacity.png)

## What the fine print says

The modern network's capacity win is bought with memory, not stored in synapses. Classic keeps d^2 = 10,000 weights and one retrieval costs a 100x100 product. Modern holds the full M x d pattern matrix and one retrieval costs a 10,000x100 product at M = 10,000. Per retrieval, the classic network is 100 times cheaper; per stored pattern, the comparison runs the other way entirely. Which trade wins depends on what you are counting.

Also: random bipolar patterns in d = 100 are nearly orthogonal, so pattern k corrupted by 15% keeps a dot-product lead of about d - 2 * 15 = 70 over rivals whose typical score is on the order of sqrt(d). That is why even beta = 2 works here. Correlated patterns would close that gap, and nothing in this repo tests that regime.

## Tests

Nine tests, run in CI on Python 3.10 and 3.11: stored patterns as fixed points for both networks, monotone energy decrease under asynchronous updates (classic) and per-step descent (modern), a stable softmax at extreme scores, the large-beta update picking the nearest stored pattern, and successful retrieval from corrupted cues at both low and moderate load.

```sh
python -m pip install -e .
python -m pytest tests/ -q
```

## Reproducing the results

```sh
python experiments/run_experiments.py
```

Rewrites assets/results.json and the capacity figure in about a minute.
