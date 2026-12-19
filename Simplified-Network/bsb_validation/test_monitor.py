"""Regression tests of disjoint time accounting and independent readouts."""
import unittest
from pathlib import Path
import tempfile,json
import numpy as np
import status,rest_report,goc_profiles,grc_drive
from protocol import ARMS,SEEDS,MF,GRC,GOC
from streams import write_result


def complete():
    conditions={}
    for arm in ARMS:
        lengths={'quiet':200,'warm':5000}
        if arm in ('control','no_gap'):lengths['rest']=7800
        lengths.update({'burst_'+str(s):1300 for s in SEEDS})
        stages={k:dict(integrated_ms=m,complete=True) for k,m in lengths.items()}
        n=sum(lengths.values())
        conditions[arm]=dict(phase='complete',integrated_ms=n,planned_ms=n,stages=stages)
    return conditions


class TestAccounting(unittest.TestCase):
    def test_totals(self):
        e=status.accounting({})
        self.assertEqual(e['percent'],0.)
        self.assertEqual(e['total_ms'],88400)
        r=status.accounting(complete())
        self.assertEqual((r['percent'],r['rest_ms'],r['background_ms'],r['finished_arms']),(100.,16000,8000,4))

    def test_partial(self):
        row=complete()['control']
        row['stages']={'quiet':dict(integrated_ms=200,complete=True),'rest':dict(integrated_ms=4300,complete=False)}
        row.update(phase='running',integrated_ms=4500)
        a=status.accounting({'control':row})
        self.assertEqual((a['rest_ms'],a['integrated_ms'],a['background_ms']),(4500,4500,500))
        row['stages']['rest']['complete']=True
        with self.assertRaises(ValueError):status.accounting({'control':row})

    def test_arm_swap(self):
        d=complete()
        d['no_grc_gaba']=d['no_gap']
        with self.assertRaises(ValueError):status.accounting(d)


class TestProfiles(unittest.TestCase):
    def test_fixed_contacts(self):
        x=goc_profiles.features()
        self.assertEqual(x['nonself_gaba_contacts'].sum(),181476-5441)
        self.assertEqual(x['gap_contacts'].sum(),2*984)

    def test_ties(self):
        x=np.array([0,0,1,4,5,5,5])
        np.testing.assert_array_equal(goc_profiles.midrank(x),[1.5,1.5,3,4,6,6,6])
        self.assertAlmostEqual(goc_profiles.rho(-x,x),-1)
        self.assertIsNone(goc_profiles.rho(x,np.ones(7)))


class TestDrive(unittest.TestCase):
    def test_edges_and_fiber_identity(self):
        t=np.array([1,30,60,70,100,125,160,165,170,200,200,240])*grc_drive.SCALE
        source=np.array([1,1,2,2,3,2,1,2,3,3,4,4])
        y=np.array([30,40,55,71,124,171,172,194])*grc_drive.SCALE
        valid,ix,prior,ev,late=grc_drive.classify(t,source,y,0,260*grc_drive.SCALE)
        np.testing.assert_array_equal(t[valid]//grc_drive.SCALE,[30,70,125,170])
        np.testing.assert_array_equal(ix,[0,1,2,3])
        np.testing.assert_array_equal(prior,[1,0,1,0])
        np.testing.assert_array_equal(ev,[1,1,0,2])
        np.testing.assert_array_equal(late,[2,1,0,3])


class TestRates(unittest.TestCase):
    def test_silence(self):
        a=rest_report.stats(np.array([[1],[0]]))
        self.assertEqual(a,dict(n=2,mean=1.,SD=1.,silent=1,total=1))
        for bad in [np.zeros((3,9),int),np.array([[-1,3]]),np.ones((2,1))]:
            with self.assertRaises(ValueError):rest_report.stats(bad)

    def test_archive_round_trip_in_temporary_folder(self):
        # A self-comparison, isolated in a temporary folder, is a check of
        # the reader. Never write these rows to the project results.
        for arm in ('control','no_gap'):
            with tempfile.TemporaryDirectory() as temp:
                base=Path(temp)
                tag='rest_windows_'+arm
                arc=rest_report.OUT/'archive'
                src=arc/(tag+'.json')
                info=json.loads(src.read_text())
                with np.load(src.with_suffix('.npz')) as f:grid=dict(f)
                path=base/'mock.json'
                info.update(interim=True,time_ms=[4000,4500],provenance={})
                for k in (MF,GRC,GOC):
                    grid[k]=grid[k][:,:1]
                    info['by_population'][k]['whole']=info['by_population'][k]['window'][0]
                write_result(path,info)
                np.savez_compressed(path.with_suffix('.npz'),**grid)
                r=rest_report.compare(arm,path)
                self.assertTrue(r['interim'])
                for k in grid:self.assertEqual(r['metrics'][k]['whole']['delta_mean_Hz'],0)
                info['by_population'][GOC]['whole']['mean']+=1
                write_result(path,info)
                with self.assertRaises(AssertionError):rest_report.compare(arm,path)


if __name__=='__main__':unittest.main()
