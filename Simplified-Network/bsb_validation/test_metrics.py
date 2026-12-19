"""Regression tests on synthetic events with known answers, no cloud access."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from streams import Events,rates,from_plan,write_result,N
from sensory import sensory_suite,add_burst
from protocol import MF,GOC,GRC,SEED,SEEDS,BG,STIM,END,plan,STEPS
from audit import check
from rhythm import crosscor,coincidence,graph,oscillation,zvalues,uniform_control


class TestMeasurements(unittest.TestCase):
    def test_capacitor_gap_discretizations(self):
        from gap_step import predict
        c=np.array([10.,15.])
        current=np.array([120.,0.])
        x=predict(-65.,.025,c,current,1.,1,'previous_peer')
        self.assertAlmostEqual(x[1,1],-65.)
        self.assertAlmostEqual(x[1,0],-65.+3./10.025)
        for mode in ('explicit','simultaneous'):
            v=predict(-65.,.025,c,current,1.,40,mode)
            self.assertAlmostEqual((v[-1]-v[0])@c,120.,places=8)
        v=predict(-65.,.025,c,current,1.,40,'previous_peer')
        self.assertLess((v[-1]-v[0])@c,120.)

    def test_goc_maximum_window_and_units(self):
        from peak_windows import describe,shortest
        spikes=[np.array([5000.,5001.,6010.,6020.,6040.]),np.array([6000.,6010.,6020.])]
        d=shortest(spikes,6000.,6040.,[23,44])
        self.assertEqual([t['cell'] for t in d['hits']],[23,44])
        self.assertEqual(d['max_Hz'],100.)
        self.assertIsNone(shortest(spikes,1.,3.,[23,44]))
        a=shortest(spikes,0.,8000.,[23,44])
        self.assertFalse(a['in_response'])
        r=describe([a,d,None])
        self.assertEqual(r['reciprocal_Hz']['mean'],550.)
        self.assertEqual(r['reciprocal_Hz']['n'],2)
        self.assertAlmostEqual(r['reciprocal_mean_interval_Hz'],1000/5.5)

    def test_replay_sampling_at_boundaries(self):
        from replay_summary import window_events
        v=np.full((48001,15),-65.,dtype=np.float32)
        v[[40000,40002,41599,41601],0]=20.
        v[41600,1]=20.
        v[22001,2]=20.
        x=window_events(v,6000,6040)
        np.testing.assert_array_equal(x[0],[2,1599])
        self.assertEqual(sum(map(len,x)),2)
        np.testing.assert_array_equal(window_events(v,5500,6000)[2],[2001])
        with self.assertRaises(ValueError):window_events(v[1:],6000,6040)

    def test_one_to_one_spike_matching(self):
        from quiet_extension import nearby
        self.assertEqual(nearby([3,5,10],[4,11],1),2)
        self.assertEqual(nearby([3,5,10],[4,11],0),0)
        self.assertEqual(nearby([3,4,5],[4],1),1)
        self.assertEqual(nearby([3,5],[1,4,7],1),1)
        self.assertEqual(nearby([],[],1),0)

    def test_conserved_half_second_counts(self):
        from streams import Events
        from rest_windows import describe
        e=Events(np.array([0,0,1,1,1,0]),np.array([4000.,4010.,4500.,6000.,7400.,8000.]),3)
        row,grid=describe(e,8)
        self.assertEqual(row['whole']['total'],4)
        self.assertEqual(row['whole']['silent'],1)
        self.assertEqual(row['active_both_halves'],1)
        self.assertEqual(row['active_only_one_half'],1)
        np.testing.assert_array_equal(grid.sum(1),[1,3,0])
        np.testing.assert_array_equal(grid.sum(0),[1,1,0,0,1,0,1,0])
        v=row['empirical_variance_Hz2']
        self.assertAlmostEqual(v['total'],v['cell_mean']+v['time_mean']+v['residual'])
        self.assertEqual(describe(e,1)[0]['whole']['total'],1)
        with self.assertRaises(ValueError):describe(e,9)

    def test_excess_sync_overlap_and_boundaries(self):
        from excess_sync import coverage,expected
        # Overlapping windows, truncation at 0 and a target across a bin edge.
        np.testing.assert_allclose(coverage([1.,2.,10.,19.],[0.,10.,20.],2.),[.6,.5])
        np.testing.assert_allclose(coverage([],[0.,10.,20.],2.),[0.,0.])
        tr=[np.array([1.,2.,12.]),np.array([1.,2.,10.,19.]),np.array([])]
        a=expected(tr,[(0,20)],10,2.)
        self.assertAlmostEqual(a[0,1],1.7)
        np.testing.assert_array_equal(a[2],np.zeros(3))
        np.testing.assert_array_equal(a[:,2],np.zeros(3))
        # Separate windows must never create new matches across the pause.
        val=expected([np.array([9.]),np.array([21.])],[(0,10),(20,30)],10,5.)
        self.assertEqual(val[0,1],0.)
        with self.assertRaises(ValueError):coverage([1.,.5],[0,1],1.)

    def test_paired_stimulus_removal(self):
        from counterfactual import schedules,assert_inputs,outcome
        for seed in SEEDS:
            a,b=schedules(seed)
            self.assertEqual(assert_inputs(a,b),20)
        source=next(k for k,t in b.items() if len(t))
        b[source]=b[source][1:]
        with self.assertRaises(ValueError):assert_inputs(a,b)
        v=outcome([0,3,2,1],[2,0,0,2])
        self.assertEqual([v[k] for k in ('n','both','additional','prevented','net_change','spike_count_change')],
                         [4,1,2,1,1,2])

    def test_pre_stimulus_windows(self):
        from baseline_windows import counts,summarize
        ev=Events(np.array([0,0,1,1,1,0,1]),np.array([5520.,5521.,5560.,5965.,6000.,6001.,6040.]),2)
        z=counts(ev)
        self.assertEqual(z.shape,(13,2))
        np.testing.assert_array_equal(z.sum(0),[2,1])
        s=summarize(z[None],np.ones(2,bool))
        self.assertAlmostEqual(s['mean_pre']['mean'],2/12)
        self.assertAlmostEqual(s['mean_post']['mean'],1)
        self.assertAlmostEqual(s['mean_excess']['mean'],1-2/12)
        self.assertEqual(s['last_window_excess']['mean'],0)
    def test_enhanced_stimulus_schedule(self):
        from fig4_protocol import schedule,TARGETS,STOP
        from protocol import BURST_MS,ids_for
        table=schedule()
        base=plan(SEED,False)
        self.assertEqual(set(table),set(ids_for(MF)))
        for i,row in table.items():
            self.assertTrue(np.all(np.diff(row)>0))
            bg=base[i][base[i]<STOP*STEPS]
            expected=np.rint(np.asarray(BURST_MS)*STEPS) if i in TARGETS else []
            np.testing.assert_array_equal(np.sort(np.r_[bg,expected]),row)
        self.assertEqual(sum(map(len,table.values())),1203)

    def test_cross_comparison_on_identical_archive(self):
        from outcomes import read,rest,HERE
        f=HERE/'results/archive/rest_control.json'
        if not f.exists():self.skipTest('Requires the reference summary')
        d=read(f)
        rows=[]
        rest(rows,'control',d,d)
        self.assertEqual(len(rows),71)
        self.assertTrue(all(item['difference'] in (None,0.) for item in rows))
        with self.assertRaises(ValueError):
            rest(rows,'control',d,dict(d,duration_ms=3900))

    def test_distinct_mf_pairs(self):
        from mf_audit import simultaneous
        # Two spikes from source 0 in bin 1, two other sources, one in bin 2.
        ii=np.array([0,0,1,2,0,1])
        t=np.array([1,1,1,1,2,2])
        self.assertEqual(simultaneous(ii,t,4),6)
        self.assertEqual(simultaneous(ii*0,t,4),0)
        from mf_audit import phase_mean
        actual,_,_=phase_mean(np.array([1.,99.,0.,35.]),np.array([0,1,1,2]),100,10)
        self.assertAlmostEqual(actual,.8+.9)
        actual,_,_=phase_mean(np.array([0.,5.,10.]),np.array([2,2,2]),100,10)
        self.assertAlmostEqual(actual,0.)

    def test_anatomy(self):
        a=check()
        self.assertEqual(a['stimulus']['interior_claw_groups'],[21068,2361,892,164,6])
        self.assertEqual(a['chemical_contacts'],482745)

    def test_silence_and_open_boundaries(self):
        data=Events(np.array([1,2,0,2,0]),np.array([5500,5990,5995,5999,6000]),3)
        r=rates({MF:data},5500,6000)[MF]
        self.assertEqual(r['silent'],1)
        self.assertEqual(r['total'],3)
        self.assertAlmostEqual(r['mean'],2.)
        self.assertAlmostEqual(r['SD'],np.std([2.,0.,4.]))
        self.assertEqual(data.window(5500,6000).counts().tolist(),[1,0,2])

    def test_pairing_and_missing_responses(self):
        from paired import paired_report
        from protocol import ARMS
        import json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            seeds=SEEDS[:3]
            for j,name in enumerate(ARMS):
                values=[{'count':i+j,'latency':None if i==1 and j else 3.*i} for i in range(3)]
                write_result(root/('burst_'+name+'.json'),dict(seeds=seeds,activity_by_trial=values))
            paired_report(root,seeds)
            r=json.loads((root/'paired_effects.json').read_text())
            self.assertTrue(r['interim'])
            diff=r['comparisons']['no_gap_minus_control']
            self.assertEqual(diff['count']['mean'],1.)
            self.assertEqual(diff['latency']['valid_seeds'],[seeds[0],seeds[2]])
            with self.assertRaises(ValueError):paired_report(root)
            with self.assertRaises(ValueError):paired_report(root,seeds[1:])
            bad=root/'burst_control.json'
            v=json.loads(bad.read_text())
            v['seeds'].reverse()
            write_result(bad,v)
            with self.assertRaises(ValueError):paired_report(root,seeds)

    def test_distance(self):
        _,near,direct,indirect,dist=graph()
        self.assertEqual(near.sum(),1226)
        self.assertTrue(np.all(near==(direct|indirect)))
        self.assertFalse(np.any(direct&indirect))
        np.testing.assert_allclose(dist,dist.T,atol=1.e-10)

    def test_session_timing(self):
        a=from_plan(plan(SEED,False,archived_rest=True))
        b=from_plan(plan(SEED,True))
        self.assertTrue(np.all(((a.ms>=200)&(a.ms<=260))|((a.ms>=4000)&(a.ms<8000))))
        self.assertTrue(np.all(((b.ms>=5200)&(b.ms<=5260))|((b.ms>=5500)&(b.ms<6500))))
        x,y=a.window(4000,4500),b.window(5500,6000)
        np.testing.assert_array_equal(x.ix,y.ix)
        np.testing.assert_allclose(x.ms-4000,y.ms-5500,atol=1.e-9)
        with self.assertRaises(ValueError):plan(SEED,True,archived_rest=True)

    def test_coincidence(self):
        a=np.array([0.,1.,2.,5.8])
        b=np.array([1.1,1.2,4.,6.,7.])
        near=~np.eye(2,dtype=bool)
        _,raw=coincidence([a,b],near)
        # Two partners near 1.0 still give one matched source spike.
        self.assertEqual(raw['coincidence'][0,1,1],.5)
        self.assertEqual(raw['coincidence'][1,0,1],.6)
        self.assertEqual(raw['coincidence'][0,1,-1],1.)
        self.assertAlmostEqual(raw['weighted'][1],5/9)

    def test_coherence_and_silence(self):
        from rhythm import population_coherence
        y=np.sin(np.arange(1600)*2*np.pi/40)
        rep,x=population_coherence(y,y)
        self.assertAlmostEqual(rep['at_10_Hz'],1.)
        rep,x=population_coherence(y,np.zeros_like(y))
        self.assertIsNone(rep['theta_max'])

    def test_crosscor_direct(self):
        trains=[np.array([0.,1.,2.,2.01,5.8]),np.empty(0),np.array([1.1,1.2,4.,6.,7.])]
        for bins,step,span in [(.5,.1,5.),(5.,.5,100.)]:
            lag,c=crosscor(trains,bins,step,span)
            for i,x in enumerate(trains):
                for j,y in enumerate(trains):
                    for t,shift in enumerate(np.arange(0,span*2,step)):
                        a=np.bincount(((x+shift)/bins).astype(int),minlength=120)
                        b=np.bincount(((y+span)/bins).astype(int),minlength=120)
                        self.assertEqual(c[i,j,t],np.minimum(a,b).sum())
            self.assertTrue(np.isnan(zvalues(c)[1]).all())

    def test_theta_null(self):
        x=np.arange(55.,4000.,1000./9.75)
        n=20
        e=Events(np.repeat(np.arange(n),len(x)),np.tile(x,n),n)
        result,raw=oscillation(e,0,4000,nnull=19)
        self.assertEqual(result['fixed_peak_3_30']['Hz'],9.75)
        self.assertAlmostEqual(result['p_theta_max'],.05)
        self.assertEqual(len(raw['count']),1600)
        self.assertLess(result['author_bins'],1600)
        silent=Events(np.empty(0,int),np.empty(0),70)
        result,raw=oscillation(silent,0,4000,nnull=1)
        self.assertIsNone(result['fixed_peak_3_30'])
        self.assertEqual(result['p_theta_max'],1.)

    def test_stimulus_denominators(self):
        cases=[]
        for seed in SEEDS[:2]:
            base=from_plan(plan(seed,False))
            model=from_plan(plan(seed,True))
            burst=add_burst(base)
            np.testing.assert_array_equal(model.window(6000,6040,False).counts(),
                                          burst.window(6000,6040,False).counts())
            c=Events(np.array([0,1,1,4,7]),np.array([6000.,6001.,6009.,6022.,6040.]),N[GRC])
            g=Events(np.array([0,0,0,3]),np.array([6001.,6006.,6090.,6003.]),N[GOC])
            cases.append({GRC:c,GOC:g,MF:model})
        results,data=sensory_suite(cases,np.ones((2,N[GRC],4)),compute_mi=False)
        self.assertEqual(results['activated_grc_40ms']['mean'],2.)
        self.assertEqual(results['goc']['cell_mean_peak_Hz']['mean'],200.)
        self.assertEqual(results['goc']['cell_mean_peak_Hz']['n'],1)
        self.assertEqual(results['goc']['median_interval_after_burst_ms'],84.)
        self.assertEqual(data['grc_latency_20'][0,1],1.)
        self.assertTrue(np.isinf(data['grc_latency_20'][0,4]))
        self.assertEqual(data['grc_latency_40'][0,4],22.)
        with tempfile.TemporaryDirectory() as tmp:
            write_result(Path(tmp)/'report.json',results)


if __name__=='__main__':
    unittest.main()
