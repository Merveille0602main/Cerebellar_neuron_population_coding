"""Fast host tests for rate/temporal metrics, with invalid and cancellation controls."""
from pathlib import Path
import unittest
import numpy as np
from rate_score import stats,summarize,effects,count,spikes
from score_circuit import hits,events as circuit_events

HERE=Path(__file__).resolve().parent


class Tests(unittest.TestCase):
    def score(self,ref,trial,invalid=False):
        m={'cases':[dict(name='test',kind='step')]}
        data={(i,0,j):sp for i,row in enumerate((ref,trial)) for j,sp in enumerate(row)}
        return stats(m,data,[invalid],np.array([4800]),.025,['soma','aa63'],'dev',0,1)

    def test_identical_rate_different_phase(self):
        a,b=self.score(([100,200],[110,210]),([98,212],[110,290]))
        self.assertTrue(b['all_equal'])
        self.assertEqual(a[0]['difference_Hz'],0.)
        self.assertEqual(b['matched_output_timing']['max_ms'],2.)
        self.assertEqual(count([100,200],0,5,.025),1)

    def test_output_missing(self):
        a,b=self.score(([200],[210]),([200],[]))
        self.assertEqual(b['soma_same'],1)
        self.assertEqual(b['both_same'],0)
        self.assertFalse(b['all_equal'])
        self.assertIsNone(a[0]['worst_matched_output_shift_ms'])

    def test_bad_state_cannot_pass(self):
        _,b=self.score(([],[]),([],[]),True)
        self.assertEqual(b['invalid'],1)
        self.assertFalse(b['all_equal'])
        self.assertEqual(b['soma_same'],0)

    def test_equal_total_opposite_cells(self):
        x=self.score(([100],[]),([],[]))[0]
        y=self.score(([],[]),([100],[]))[0]
        b=summarize(x+y)
        self.assertEqual(b['mean_signed_Hz'],0.)
        self.assertEqual(b['activation_changes'],2)
        self.assertEqual(b['absolute_count_error'],2)
        self.assertEqual(b['both_same'],0)

    def test_effect_direction(self):
        pair=[dict(case=f'input10_{i}',kind='paired',valid=True,ref=2-i,trial=i,
              window_ref=1,window_trial=1) for i in (0,1)]
        out=effects(pair)
        self.assertEqual(out['total']['reversed'],1)
        self.assertEqual(out['evoked']['same'],1)

    def test_circuit_counts_and_ticks(self):
        v=np.full((400,2),-65.)
        v[0:3,0]=1.
        v[99:101,1]=1.
        a=hits(v,-20.)
        b=np.roll(a,1,axis=0)
        self.assertEqual(int(a.sum()),2)
        compare=circuit_events(a,b,.025,True)
        self.assertEqual(compare['count_mismatch'],0)
        self.assertEqual(compare['ticks_differ'],4)
        self.assertEqual(compare['max_matched_ms'],.025)
        self.assertEqual(compare['ref_Hz']['mean'],100.)

    def test_non_somatic_output_is_required(self):
        ref=spikes(HERE.parent/'results/events_ref.npz')
        self.assertEqual(len(ref['dev_0.025_ref','step70','soma']),1)
        self.assertEqual(len(ref['dev_0.025_ref','step70','pf250']),18)
        self.assertEqual(len(ref['challenge_0.025_ref','long65','pf250']),36)


if __name__=='__main__':unittest.main()
