"""Run with python -B -m unittest test_paired_metrics in the analysis environment."""
import ast
import unittest
import numpy as np
from paired_metrics import (SEEDS, SIM, GOC, STIM, N, contrast_row, graph, measures,
                            response_synchrony, schedule_hash)
from streams import Events
from rest_supplement import schedule


class ReadoutTests(unittest.TestCase):
    def test_schedule_keeps_frozen_integrator(self):
        src=(SIM/'bsb_validation/simulate.py').read_bytes()
        program=schedule(src)
        old,=(f for f in ast.parse(src).body if getattr(f,'name',None)=='run')
        new=program.body[0]
        base=lambda fn:next(x for x in fn.body if getattr(x,'name',None)=='integrate')
        self.assertEqual(ast.dump(base(new)),ast.dump(base(old)))
        calls=[ast.unparse(n) for n in ast.walk(program) if isinstance(n,ast.Call)
               and getattr(n.func,'id',None)=='integrate']
        self.assertEqual(calls,["integrate('quiet', 0, REST_INIT)",
                                "integrate('rest', REST_INIT, REST_END, SEED)"])
        with self.assertRaises(ValueError):
            schedule(src+b' ')

    def test_pairing_is_by_inputs(self):
        x=np.asarray(SEEDS,dtype=float)
        r=contrast_row('version','control','unit',x,x-2)
        self.assertEqual((r['delta'],r['lo95'],r['hi95'],r['negative']),(-2,-2,-2,10))
        with self.assertRaises(ValueError):
            contrast_row('version','control','unit',x[:-1],x[:-1])

    def test_shift_predictor(self):
        _,near,*_=graph()
        i,j=np.argwhere(near)[0]
        def trial(t):
            return {GOC:Events(np.array([i,j]),STIM+np.array([t,t+1.]),N[GOC])}
        a,b=trial(4.),trial(24.)
        r=response_synchrony([a,b])
        self.assertTrue(r[0,0]>0)
        self.assertEqual(r[0,1],0)
        self.assertEqual(response_synchrony([a,a])[0,1],r[0,0])
        trains=a[GOC].window(STIM,STIM+40).tracks()
        obs,_=measures(trains,[(STIM,STIM+100)])
        self.assertAlmostEqual(obs['width_ms'][50]['near']['observed'],r[0,0])
        self.assertAlmostEqual(r[0,0],2/(near[i].sum()+near[j].sum()))

    def test_events_are_id_sensitive(self):
        a=Events(np.array([0,1]),np.array([1.,3.]),2)
        b=Events(np.array([1,0]),np.array([3.,1.]),2)
        c=Events(np.array([1,0]),np.array([1.,3.]),2)
        self.assertEqual(schedule_hash(a,0,4),schedule_hash(b,0,4))
        self.assertNotEqual(schedule_hash(a,0,4),schedule_hash(c,0,4))
