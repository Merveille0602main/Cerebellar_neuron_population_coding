"""Run against real released archives and guard against accidental self-pairing."""
from pathlib import Path
import unittest,json
import numpy as np
import paired_report as pair
from paired_study import bootstrap,rest_suite,measures,sensory_suite,isolation
from protocol import GOC,GRC,SEEDS,REST_BG,REST_END
from streams import read_author
from sensory import verify_author_stimulus
from verify import audit_stages,pace,clamp,recurrent
from unittest.mock import patch
from copy import deepcopy
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'evidence/bsb-2006764'
REF=HERE.parent/'evidence/bsb_reference/events'


class Tests(unittest.TestCase):
    def test_hashes_and_counts(self):
        data=audit_stages()
        self.assertEqual(data['stimulated_glomeruli'],87)
        self.assertEqual(data['extra_receiver_rows'],9538)
        self.assertEqual(data['reference_startup']['control']['events'],86)

    def test_controls(self):
        x=BASE/'control'
        with self.assertRaises(ValueError):pair.validate(x,x)
        rec=pair.meta(x)
        y=deepcopy(rec)
        y['hashes']['calibration']='unit-test'
        y['model']['startup_enabled_ids']=list(range(36))
        for k in ['spec','runtime','source','accelerator']:
            bad=deepcopy(y)
            bad['hashes'][k]='wrong'
            with patch.object(pair,'meta',side_effect=[rec,bad]),self.assertRaisesRegex(ValueError,k):
                pair.validate(x,BASE/'no_gap')
        bad=deepcopy(y)
        bad['seed_list']=[0]+list(SEEDS)[1:]
        with patch.object(pair,'meta',side_effect=[rec,bad]),self.assertRaisesRegex(ValueError,'seed_list'):
            pair.validate(x,BASE/'no_gap')

    def test_rest(self):
        ev,_=read_author(REF/'oscillations_4Hz.npz')
        data,_=rest_suite(ev,REST_BG)
        self.assertEqual(data['rate'][GOC]['total'],5157)
        self.assertEqual(data['rate'][GRC]['total'],94142)
        for p in (GOC,GRC):
            self.assertAlmostEqual(data['oscillations'][p]['author_smooth_theta_local']['Hz'],9.75)
        g,_=measures(ev[GOC].window(REST_BG,REST_END).tracks(),[(REST_BG,REST_END)])
        self.assertAlmostEqual(g['width_ms'][50]['near']['observed'],.39004090844971084)
        self.assertEqual(g['width_ms'][50]['near']['hits'],35945)

    def test_sensory(self):
        tracks=[verify_author_stimulus(*read_author(p)) for p in sorted(REF.glob('results_sensory_burst_*.npz'))]
        self.assertEqual(len(tracks),10)
        data,_=sensory_suite(tracks,compute_mi=False)
        counts=[pair.burst(t)[GRC]['active'] for t in tracks]
        np.testing.assert_array_equal(counts,data['activated_grc_40ms']['per_trial'])
        self.assertAlmostEqual(np.mean(counts),3389.5)
        self.assertEqual(bootstrap(np.subtract(counts,counts))['input_bootstrap_95'],[0.,0.])
        with self.assertRaises(ValueError):bootstrap(counts[:-1])

    def test_intrinsic(self):
        d=pace()
        self.assertEqual(d['calibrated']['count'],51)
        self.assertLessEqual(d['calibrated']['neuron']['max_ms'],.02500001)
        for cases in clamp().values():
            for scores in cases.values():
                self.assertLess(scores[1],1e-7)
                self.assertGreater(min(scores[0],scores[2]),.01)

    def test_model_delays_and_bounded_release(self):
        x=json.loads((HERE/'results/input_check.json').read_text())
        self.assertEqual(x['active_initialization_sites'],36)
        self.assertEqual(x['schedules_checked'],11)
        self.assertEqual(len(x['delivery_ticks']),9)
        for name,ticks in x['delivery_ticks'].items():
            self.assertEqual(ticks,0 if name.startswith('glomerulus') else 41 if name=='golgi_to_golgi_gaba' else 40)
        r=json.loads((HERE/'results/release.json').read_text())
        native=r['GoCAMPAPF2020']
        self.assertEqual(native['violations'],700)
        for name in ('CappedAMPAPF','CappedAMPAAA'):
            self.assertEqual(r[name]['violations'],0)
            self.assertGreaterEqual(r[name]['lowest_available'],-1.e-12)
            self.assertLessEqual(r[name]['max_utilization'],1.)
            self.assertAlmostEqual(native['charge_fC']['single'],r[name]['charge_fC']['single'])

    def test_recurrent_timing(self):
        x=recurrent('phase','center')
        self.assertEqual(x['author']['same_tick'],87)
        self.assertEqual(x['NEURON']['same_tick'],89)
        self.assertEqual(x['author']['identical_counts'],70)
        self.assertEqual(x['author']['first_exact'],70)
        y=recurrent('recurrent1','center')
        self.assertLess(x['author']['windows']['0_200']['mae_mV'],y['author']['windows']['0_200']['mae_mV'])
        z=recurrent('no_gap','none')
        self.assertEqual(z['author']['identical_counts'],70)
        off=recurrent('phase_no_gap','none')
        self.assertEqual(off['NEURON']['same_tick'],93)
        self.assertEqual(off['author']['same_tick'],89)
        self.assertEqual(off['author']['identical_counts'],70)
        self.assertEqual(off['author']['first_exact'],70)
        self.assertLess(off['author']['windows']['0_200']['mae_mV'],z['author']['windows']['0_200']['mae_mV'])

    def test_chemical_and_gap_contrasts(self):
        effects={'control':0,'no_gap':3,'no_grc_gaba':7,'no_goc_inhibition':8}
        records={}
        for arm,n in effects.items():
            records[arm]={'warm_200_2300':[{'spikes':n,'silent':0}]*2,
                'trials':{'burst_'+str(s):{lab:{p:{'active':1,'spikes':s+f*n} for p in (GRC,GOC)}
                for lab,f in [('baseline',1),('calibrated',2)]} for s in SEEDS}}
        result=isolation(records)
        self.assertEqual(result['chemical_at_gap_off']['baseline'][GOC]['spikes']['mean_delta'],5)
        self.assertEqual(result['gap_at_chemical_on']['calibrated'][GOC]['spikes']['mean_delta'],6)
        self.assertEqual(result['chemical_at_gap_off']['change_in_effect'][GOC]['spikes']['mean_delta'],5)
        self.assertEqual(result['goc_to_grc']['baseline'][GRC]['spikes']['mean_delta'],7)

if __name__=='__main__':unittest.main()
