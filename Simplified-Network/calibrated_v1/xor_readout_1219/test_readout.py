"""Smoke tests on generated inputs only. No simulated output is read or invented."""
import unittest,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import design as d, analyze as a

class Check(unittest.TestCase):
    def test_groups_and_no_test_leakage(self):
        x=np.random.default_rng(14).normal(size=(a.ROWS,5))
        W=a.weights(x)
        for seed in d.SEEDS:
            tr,te=a.GROUP!=seed,a.GROUP==seed
            self.assertFalse(W[te][:,te].any())
            X=x[tr]-x[tr].mean(0)
            y=a.Y[tr]
            beta=np.linalg.solve(X.T@X+.01*np.mean((X*X).sum(1))*np.eye(5),X.T@y)
            np.testing.assert_allclose((W@a.Y)[te],(x[te]-x[tr].mean(0))@beta,atol=1e-10)
    def test_shift_scale(self):
        x=np.random.default_rng(5).normal(size=(a.ROWS,23))
        np.testing.assert_allclose(a.weights(x),a.weights(4*x+2),atol=2e-10)
        np.testing.assert_allclose(a.weights(np.ones((a.ROWS,1)))@a.Y,0,atol=1e-10)
    def test_reject_duplicate_and_count_bits(self):
        z=dict(gr_at=np.array([102,103,103]),gr_ix=np.array([1,0,1]),gr_mask=np.array([1,3,6]))
        np.testing.assert_array_equal(a.counts(z,'gr',2,100,103),[1,1])
        z['gr_ix'][-1]=0
        with self.assertRaises(AssertionError): a.counts(z,'gr',2,100,103)
    def test_factorial(self):
        spec=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'data/full-v2/spec'
        ids,gl,src,dual=a.sources(spec)
        self.assertEqual(dual.sum(0).tolist(),[265,292,292,222])
        x=[]
        for s in d.SEEDS:
            bg,burst=d.stimulus(s,ids['mossy_fibers'])
            for pair in d.PAIRS:
                x.append([(v>=d.ON).sum()+len(burst)*(m in pair) for m,v in bg.items()])
        x=np.array(x)
        scores=a.weights(x)@a.Y
        self.assertLess(np.abs(scores[:,0]).max(),a.TOL)
        self.assertEqual(a.metrics(scores[:,0],a.Y[:,0])['accuracy'],.5)
        self.assertTrue((scores[:,1:]*a.Y[:,1:]>0).all())
        sel=np.searchsorted(ids['mossy_fibers'],d.CHOICES)
        z=(x[:,sel[:,0]]-x[:,sel[:,1]]).prod(1)
        self.assertEqual(a.metrics(a.weights(z)@a.Y[:,0],a.Y[:,0])['accuracy'],1.)
        w=a.weights(z)
        self.assertEqual(a.null_test(w)['as_good'],2)
        self.assertEqual(a.null_test(a.weights(x))['polarities'],1024)

if __name__=='__main__':
    unittest.main(argv=sys.argv[:1],verbosity=2)
