"""Fast event and numerical regression checks; no full-scale build or long run."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
from pursuit_runtime import activate
activate()
import brainstate as bs
import brainunit as u
import braincell as bc
import jax
import numpy as np
import unittest
from binned_source import BinnedEventSequence
from load_mf_stimulus import SPEC, DT_MS, RUN_DURATION_MS, load_stimulus
from run_pursuit import histogram_rate


class PursuitTest(unittest.TestCase):
    def check_sources(self, rows, keys, delays, query):
        native = bc.EventSequence.from_times([np.array(t) * u.ms for t in rows])
        binned = BinnedEventSequence.from_times(
            [np.array(t) * u.ms for t in rows], dt_ms=DT_MS,
            duration_ms=RUN_DURATION_MS, max_unique_sources=len(rows),
            delays_ms=tuple(np.unique(delays)))
        np.testing.assert_array_equal(native.events.source_index, binned.events.source_index)
        np.testing.assert_array_equal(native.events.time.to_decimal(u.ms), binned.events.time.to_decimal(u.ms))
        funcs = [jax.jit(lambda t, source=source: source.event_count(
            np.array(keys), t=t * u.ms, delay=np.array(delays) * u.ms, dt=DT_MS * u.ms))
                 for source in (native, binned)]
        for t in query:
            np.testing.assert_array_equal(np.asarray(funcs[0](t)), np.asarray(funcs[1](t)))

    def test_boundary_counts_and_multiplicity(self):
        rows = [[0, 0.0124999, 0.0125, 0.025, 0.026], [],
                [0.055, 0.055, 0.0875], [1099.9999]]
        self.check_sources(rows, [2, 0, 1, 0, 3], [0, 0, 0, 0.05, 0.025],
                           np.r_[np.arange(0, 0.25, DT_MS), 1100, 1100.025])
        binned = BinnedEventSequence.from_times([np.array(rows[2])*u.ms],
                    dt_ms=DT_MS, duration_ms=RUN_DURATION_MS)
        self.assertEqual(int(np.asarray(binned.event_count(
            np.array([0]), t=0.05*u.ms, delay=0*u.ms, dt=DT_MS*u.ms))[0]), 2)
        self.assertEqual(int(np.asarray(binned._counts.value).sum()), 3)

    def test_actual_source_rows(self):
        s = load_stimulus("C20_contra_R001")["spike_times_ms"]
        with np.load(SPEC / "populations/mossy_fibers.npz") as f:
            ids = f["source_ids"]
        self.check_sources([s[int(k)] for k in ids], [0, 30, 80, 116],
                           [0, 0, 0, 0], [0, 0.025, 1.65, 100, 522.45, 1099.975, 1100])

    def test_final_rate_bin(self):
        centers, rates = histogram_rate(np.array([0, 99.99, 1100]), np.arange(2), RUN_DURATION_MS)
        self.assertEqual(len(centers), 44)
        self.assertTrue(np.isfinite(rates).all())
        edges = np.r_[np.arange(0, RUN_DURATION_MS, 25), RUN_DURATION_MS]
        edges = np.delete(edges, -2)
        self.assertAlmostEqual(float(np.sum(rates * 2 * np.diff(edges) / 1000)), 3)

    def test_receptor_count_and_cdur_semantics(self):
        # Test the actual MF->GrC receptor class, not a reimplementation.
        from cerebellar_reproduction.paper_synapses import GrCAMPA2020
        one, two = [GrCAMPA2020((1,), temperature_celsius=32.) for _ in range(2)]
        for model in (one, two):
            model.init_state()
        with bs.environ.context(t=0*u.ms, dt=DT_MS*u.ms):
            one.apply_events(np.array([1.])*u.uS)
            two.apply_events(np.array([2.])*u.uS)
        np.testing.assert_array_equal(one.y.value, two.y.value)
        saved = np.asarray(two.y.value).copy()
        with bs.environ.context(t=0.1*u.ms, dt=DT_MS*u.ms):
            two.apply_events(np.array([1.])*u.uS)
        np.testing.assert_array_equal(two.y.value, saved)
        self.assertEqual(float(np.asarray(two.last_event_ms.value)[0]), 0)
        with bs.environ.context(t=0.3*u.ms, dt=DT_MS*u.ms):
            two.apply_events(np.array([1.])*u.uS)
        self.assertAlmostEqual(float(np.asarray(two.last_event_ms.value)[0]), 0.3)

    @staticmethod
    def construct_delayed_network():
        from braincell.network._testing import make_soma_tree, step_up_solver, step_down_solver
        from braincell.filter import at
        net = bc.Network("continuation_test")
        pre = bc.Cell(make_soma_tree(), cv_policy=bc.CVPerBranch(), pop_size=(1,),
                      V_init=-10.0*u.mV, V_th=0.0*u.mV, solver=step_up_solver)
        post = bc.Cell(make_soma_tree(), cv_policy=bc.CVPerBranch(), pop_size=(1,),
                       V_init=-65.0*u.mV, solver=step_down_solver)
        post.place(at("soma", 0.5), bc.mech.Synapse("ExpSyn", tau=2*u.ms,
                                                   e=0*u.mV, name="exp"))
        post.record("g", bc.observe.synapse(name="exp").state("g"))
        net.add_population("pre", pre)
        net.add_population("post", post)
        source = bc.VoltageCrossingSource(pre, location=at("soma", 0.5),
                                          threshold=0*u.mV, name="delayed_source")
        net.connect("delayed", source=source, synapse=post.synapses["exp"],
                    delay=0.1*u.ms, weight=1*u.uS)
        return net

    def test_segmented_native_run_preserves_delayed_events(self):
        # Native run continuity is a lower-level test, not a full pursuit recorder run.
        flat, segmented = self.construct_delayed_network(), self.construct_delayed_network()
        whole = flat.run(dt=DT_MS*u.ms, duration=0.3*u.ms)
        first = segmented.run(dt=DT_MS*u.ms, duration=0.075*u.ms)
        second = segmented.run(dt=DT_MS*u.ms, duration=0.225*u.ms)
        g_whole = np.asarray(whole.traces["post"]["g"].to_decimal(u.uS))
        g_split = np.concatenate([np.asarray(x.traces["post"]["g"].to_decimal(u.uS))
                                  for x in (first, second)])
        self.assertGreater(float(g_whole.max()), 0)
        np.testing.assert_allclose(g_whole, g_split, rtol=0, atol=1e-12)
        np.testing.assert_allclose(whole.time.to_decimal(u.ms),
            np.concatenate([x.time.to_decimal(u.ms) for x in (first, second)]), rtol=0, atol=1e-12)

    def test_segmented_custom_scan_preserves_delayed_events(self):
        # Mirrors the upstream recorder's net.update scan on a two-cell diagnostic.
        # This does not claim a full-scale recorder or biological-cell validation.
        def setup():
            net = self.construct_delayed_network()
            net.prepare_run(dt=DT_MS*u.ms)
            cells = [entry.cell for entry in net.populations.values()]
            post = net.populations["post"].cell
            layout = post._get_synapse_store().layout_id("ExpSyn")
            receptor = post._runtime.get_runtime_node(layout)
            @bs.transform.jit
            def core(ticks):
                def step(unused, tick):
                    t = tick*DT_MS*u.ms
                    with bs.environ.context(t=t, dt=DT_MS*u.ms):
                        for cell in cells:
                            cell._set_current_time(t)
                        net.update()
                        return unused, receptor.g.value.to_decimal(u.uS)
                return bs.transform.scan(step, 0, ticks)[1]
            return core
        flat, split = setup(), setup()
        whole = np.asarray(flat(np.arange(12)))
        pieces = np.concatenate([np.asarray(split(np.arange(3))), np.asarray(split(np.arange(3,12)))])
        self.assertGreater(float(whole.max()), 0)
        np.testing.assert_allclose(whole, pieces, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
