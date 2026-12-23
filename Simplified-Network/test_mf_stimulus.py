"""Fast stimulus checks. Set PURSUIT_TEST_BUILD=1 for one costly full build."""
import os
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import load_mf_stimulus as loader

ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "load_mf_stimulus.py"
DATA = ROOT / "data/stimuli/pursuit_20"


class StimulusFilesTest(unittest.TestCase):
    def test_all_trials_and_paths(self):
        names = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*")}
        self.assertTrue(all(n.isascii() for n in names))
        self.assertEqual(len(list(DATA.rglob("*.csv"))), 103)
        self.assertEqual(len(loader.read_rows(DATA / "conditions.csv")), 2)
        with np.load(loader.SPEC / "populations/mossy_fibers.npz") as f:
            ids = f["source_ids"].tolist()
        mapping = loader.read_rows(DATA / "mf_mapping.csv")
        self.assertEqual([int(r["source_id"]) for r in mapping], ids)
        self.assertEqual(len(ids), 117)
        trials = loader.read_rows(DATA / "trials.csv")
        self.assertEqual(len(trials), 100)
        expected = {f"C20_{side}_R{i:03d}" for side in ("ipsi", "contra") for i in range(1, 51)}
        self.assertEqual({r["simulation_id"] for r in trials}, expected)
        total = 0
        for row in trials:
            sim = row["simulation_id"]
            with self.subTest(simulation_id=sim):
                self.assertEqual(row["event_file"], f"spikes/{sim}.csv")
                self.assertEqual(loader.sha256(DATA / row["event_file"]), row["sha256"])
                loaded = loader.load_stimulus(sim)
                schedule = loaded["spike_times_ms"]
                self.assertEqual(list(schedule), ids)
                self.assertEqual(sum(map(len, schedule.values())), int(row["n_events"]))
                self.assertEqual(loaded["metadata"]["event_file"], str(DATA / row["event_file"]))
                total += sum(map(len, schedule.values()))
        self.assertEqual(total, 414443)

    def test_invalid_ids(self):
        for sim in ("C20_contra_R000", "C20_ipsi_R051", "C20_ipsi_R1", "C30_ipsi_R001",
                    "../C20_ipsi_R001", ""):
            with self.subTest(sim=sim), self.assertRaises(ValueError):
                loader.load_stimulus(sim)

    def test_prompted_validate_only(self):
        with TemporaryDirectory(prefix="mf_load_test_") as tmp:
            report = Path(tmp) / "loading.json"
            result = subprocess.run([sys.executable, "-B", str(ENTRY), "--validate-only",
                                     "--report", str(report)], input="C20_contra_R001\n",
                                    cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("请输入刺激编号", result.stdout)
            metadata = json.loads(report.read_text(encoding="utf8"))
            self.assertEqual(metadata["total_mf_events"], 4179)
            self.assertEqual(metadata["empty_mf_count"], 8)
            self.assertNotIn("population_counts", metadata)

    @unittest.skipUnless(os.environ.get("PURSUIT_TEST_BUILD") == "1",
                         "Opt in with PURSUIT_TEST_BUILD=1; full build can use substantial RAM/time.")
    def test_full_scale_build(self):
        # Exercise the context-managed API and calibration identity, without integrating.
        with loader.build_stimulated_network("C20_contra_R001") as (network, stimulus):
            metadata = stimulus["metadata"]
            self.assertEqual(metadata["verified_mf_event_rows"], 4179)
            self.assertEqual(metadata["verified_glomerulus_event_rows"], 86564)
            self.assertEqual(metadata["population_counts"], {
                "mossy_fibers": 117, "glomerulus": 2336,
                "granule_cell": 28615, "golgi_cell": 70})
            self.assertEqual(network.connections.n_rows, 623575)
            self.assertEqual(metadata["native_junction"]["physical_contacts"], 1041)
            self.assertFalse(metadata["dynamics_run"])
            self.assertEqual(metadata["dt_ms"], 0.025)
            self.assertFalse(any(k in network.populations
                                 for k in ("direct_initializer", "stimulus_device")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
