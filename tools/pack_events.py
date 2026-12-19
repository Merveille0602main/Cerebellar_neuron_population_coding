"""Export only spikes, input ticks and completed-session provenance from the cloud output."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

SIM = Path(__file__).resolve().parents[1] / "Simplified-Network"
sys.path.insert(0, str(SIM / "bsb_validation"))
from protocol import ARMS, DT, SEEDS, STEPS, GRC, GOC, MF, ids_for
from streams import read_model

VERSIONS = {"baseline": "bsb-2006764", "calibrated": "calibrated-v1-1218a"}


def pack(root, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"dt_ms": DT, "threshold_mV": -20, "arms": {}}
    for version, folder in VERSIONS.items():
        for arm in ARMS:
            source = root / folder / arm
            rest = source if arm in ("control", "no_gap") else root / "rest-v1-1218a" / version / arm
            name = f"{version}_{arm}"
            arrays = {p + "_ids": ids_for(p) for p in (MF, GRC, GOC)}
            record = {}
            for session in ["rest", *(f"burst_{seed}" for seed in SEEDS)]:
                path = (rest if session == "rest" else source) / session
                meta = json.loads((path.parent / "summary.json").read_bytes())
                if meta["arm"] != arm or meta["phase"] != "complete" or meta["bits"] != 64:
                    raise ValueError(f"Incomplete or mismatched session {path}")
                if ("calibration" in meta["hashes"]) != (version == "calibrated"):
                    raise ValueError(f"Wrong version {path}")
                data = read_model(path, threshold=-20, verify_trace=True)
                for pop, prefix in ((MF, "mf"), (GRC, "gr"), (GOC, "go")):
                    ev = data[pop]
                    ticks = np.rint(ev.ms * STEPS).astype(np.int32)
                    np.testing.assert_array_equal(ticks / STEPS, ev.ms)
                    if ev.n >= 65536:
                        raise ValueError("Event index out of range")
                    arrays[f"{session}_{prefix}_ix"] = ev.ix.astype(np.uint16)
                    arrays[f"{session}_{prefix}_at"] = ticks
                entry = meta["sessions"][session]
                if session != "rest":
                    with np.load(path / "calcium.npz", allow_pickle=False) as ca:
                        if int(ca["steps"]) != 500 * STEPS:
                            raise ValueError(f"Wrong calcium window in {path}")
                        if ca["mean_uM"].shape != (len(ids_for(GRC)), 4):
                            raise ValueError("Unexpected calcium layout")
                record[session] = {k: entry[k] for k in ("from", "to", "seed", "spikes_m20", "mf_hash")}
            dest = output / (name + ".npz")
            np.savez_compressed(dest, **arrays)
            manifest["arms"][name] = dict(sessions=record, hashes=meta["hashes"],
                                           sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            print(name, len(record), dest.stat().st_size, flush=True)
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Root containing both campaigns and rest-v1-1218a")
    parser.add_argument("output", type=Path, help="New directory, must not exist")
    opts = parser.parse_args()
    pack(opts.raw, opts.output)
