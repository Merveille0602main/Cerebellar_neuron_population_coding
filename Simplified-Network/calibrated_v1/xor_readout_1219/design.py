"""Frozen 2-by-2 stimulus design. Times in integration ticks, IDs in full-v2 space."""
import numpy as np
from itertools import product
from hashlib import sha256

SEEDS = tuple(range(19101, 19111))
ARMS = ('control', 'no_grc_gaba')
CHOICES = ((213, 223), (214, 222))
PAIRS = tuple(product(*CHOICES))
LABELS = np.array([1., -1., -1., 1.])
TICKS = 40
T0, PRE, DUR = 6200, 20, 20
ON = (T0 + PRE) * TICKS
END = ON + DUR * TICKS
EMPTY = np.empty(0, np.int32)

def stimulus(seed, ids):
    """All four combinations share all background spikes and all burst times."""
    assert seed in SEEDS
    rng = np.random.default_rng(seed)
    jitter = rng.integers(-20, 21, 3)
    burst = np.asarray([1, 5, 9, 15], np.int32) * TICKS + ON
    burst[1:] += jitter
    bg = {}
    for mid in sorted(map(int, ids)):
        n = rng.poisson(4 * (PRE+DUR) / 1000)
        arr = np.sort(rng.choice(np.arange(T0*TICKS, END), size=n, replace=False)).astype(np.int32)
        if mid in sum(CHOICES, ()):
            assert not np.intersect1d(arr, burst).size
        bg[mid] = arr
    return bg, burst

def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
