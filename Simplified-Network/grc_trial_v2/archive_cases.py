"""Short, reset-state GrC open-loop inputs from the ten BSB sensory extracts.

Keep [5800, 6100) ms on the calibrated 0.025 ms grid. The burst occurs
200 ms into this trial. GoC somatic crossings plus 1 ms are a proxy for
terminal arrival, as in grc_replay. No initial state or recorded GrC output
is supplied. Use these trials to compare full and reduced cells from the
same reset, not as a replay of the author's complete 6.1 s trajectory.
"""
import numpy as np

from protocol import (BURST_IDS, BURST_MS, DT, GOC, GRC, INIT_IDS, MF, SIM,
                      SPEC, STEPS, ids_for, pairs)
from sensory import verify_author_stimulus
from streams import read_author


ROOT = SIM / "runs/bsb_reference/events"
START, STOP = 5800, 6100


def _dendrites():
    """Resolve the same HDF5 segments as the calibrated 64-CV template."""
    from cerebellar_reproduction.granular_layer import _folded_mapping
    from cerebellar_reproduction.paper_granule_cell import build_paper_granule_morphology

    shape = build_paper_granule_morphology(fold_pf=True)
    mapping = _folded_mapping(SIM / "data/morphologies.hdf5", shape)
    names = {f"dendrite_{i}": i for i in range(4)}
    return {key: names[site.branch_name] for key, site in mapping.locations.items()
            if site.branch_name in names}


def _sites(ids, dendrites):
    """Map partners by anatomical claw, never by the contact-table row order."""
    parent = {int(g): int(m) for m, g in pairs("mossy_to_glomerulus")}
    sites = {int(cid): {"exc": [None]*4, "inh": [None]*4} for cid in ids}
    for channel, route in (("exc", "glomerulus_to_granule"), ("inh", "golgi_to_granule")):
        with np.load(SPEC / "connectivity" / (route + ".npz"), allow_pickle=False) as f:
            presyn, postsyn = f["cell_pairs"].T
            segment = f["compartment_pairs"][:, 1]
        for j in np.flatnonzero(np.isin(postsyn, ids)):
            claw = dendrites[int(segment[j])]
            targets = sites[int(postsyn[j])][channel]
            if targets[claw] is not None:
                raise ValueError(f"Multiple {channel} contacts on GrC {postsyn[j]} claw {claw}")
            source = int(presyn[j])
            targets[claw] = parent[source] if channel == "exc" else source
    for cid, site in sites.items():
        if None in site["exc"] or len(set(site["exc"])) != 4:
            raise ValueError(f"Expected four different parent MFs on GrC {cid}")
    return sites


def _arrival(ms, delay=0.0):
    ticks = np.floor((np.asarray(ms) + delay)*STEPS + 0.5).astype(np.int64)
    ticks = ticks[(ticks >= START*STEPS) & (ticks < STOP*STEPS)]
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("Unordered or coincident events on one receptor")
    return ((ticks - START*STEPS)*DT).tolist()


def cases():
    """Return 10 trials by 15 cells, ordered by archive filename then recorded ID."""
    files = sorted(ROOT.glob("results_sensory_burst_*.npz"))
    if len(files) != 10 or STEPS != 40 or DT != 0.025:
        raise ValueError("Expected the ten calibrated-grid sensory extracts")
    hashes, result = set(), []
    burst = _arrival(BURST_MS)
    for trial, path in enumerate(files):
        ev, meta = read_author(path)
        if not meta["whole_hash_verified"] or meta["zenodo"] != 7235051:
            raise ValueError(f"Unverified source {path}")
        hashes.add(meta["output_sha256"])
        # Its return value merges the burst into MF events. Keep these separate.
        verify_author_stimulus(ev, meta)
        with np.load(ROOT / "waveforms" / (path.stem + "_volt.npz"), allow_pickle=False) as f:
            ids = f[GRC + "_ids"]
            if trial == 0:
                if len(ids) != 15 or len(np.unique(ids)) != len(ids):
                    raise ValueError("Expected the 15 distinct recorded GrCs")
                sites = _sites(ids, _dendrites())
            np.testing.assert_array_equal(ids, list(sites))
            for m in INIT_IDS:
                if _arrival(f[f"initial_mf_{m}"]):
                    raise ValueError("Unexpected initializer in replay window")
        bg = {int(m): _arrival(x) for m, x in zip(ids_for(MF), ev[MF].tracks(), strict=True)}
        go = {int(g): _arrival(x, 1.) for g, x in zip(ids_for(GOC), ev[GOC].tracks(), strict=True)}
        for cid, site in sites.items():
            result.append(dict(name=f"arc{trial:02d}_{cid}", kind="archive", clamp=[],
                               exc=[bg[m].copy() for m in site["exc"]],
                               inh=[go[g].copy() if g is not None else [] for g in site["inh"]],
                               burst=[burst.copy() if m in BURST_IDS else [] for m in site["exc"]]))
    if len(hashes) != 10:
        raise ValueError("Duplicate archive extracts")
    return result
