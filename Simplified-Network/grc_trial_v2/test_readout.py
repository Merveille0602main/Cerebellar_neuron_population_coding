"""Regression tests against the raw small bank. Run after simulate_trial.py."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from compare import OUT, compare, read


class DetectorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a,cls.v=read(OUT/'raw','dev_0.025_ref')

    def score(self,trial,b=None):
        with tempfile.TemporaryDirectory() as d:
            return compare(self.a,b or self.a,self.v,trial,'test',Path(d))

    def test_identical(self):
        rep=self.score(self.v)
        self.assertTrue(rep['passed'])
        self.assertGreater(rep['detector_ticks_when_counts_match']['total'],0)

    def test_missing_axonal_output_rejects_despite_somatic_match(self):
        y=np.array(self.v)
        y[:,7,20]=-65.
        rep=self.score(y)
        self.assertFalse(rep['passed'])
        self.assertEqual(rep['count_mismatch_cases_sites']['soma'],0)
        self.assertEqual(rep['count_mismatch_cases_sites']['pf'],1)

    def test_three_late_ticks_reject(self):
        y=np.array(self.v)
        y[3:,7,20]=self.v[:-3,7,20]
        rep=self.score(y)
        self.assertEqual(rep['count_mismatch_cases_sites']['pf'],0)
        self.assertFalse(rep['passed'])

    def test_unequal_input_rejects(self):
        b=copy.deepcopy(self.a)
        b['cases'][0]['clamp']=[[0.,1.,1.]]
        with self.assertRaises(ValueError):
            self.score(self.v,b)

    def test_bad_calcium_rejects(self):
        y=np.array(self.v)
        y[:,0,-1]*=1.10
        self.assertEqual(self.score(y)['failures'],['rest'])


if __name__=='__main__':
    unittest.main()
